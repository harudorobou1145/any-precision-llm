# 初读建议：先看 gather_codebook，再看 TrainableAnyPrecisionLinear.forward。
# 张量（Tensor）可以先理解为按行、列等维度排列的数。这里用两张表表示权重：
# indices 存整数编号，codebook（码本）存编号对应的实际数值。W4 表示用 4 位编号，有 16 种取值。
from contextlib import contextmanager  # 文件末尾用它定义可配合 with 使用的函数。
from pathlib import Path  # 用路径对象定位模型文件，/ 在路径之间表示拼接。

import torch  # 张量运算、设备管理和自动求梯度。
from torch import nn  # 神经网络的层（Module）和可训练参数（Parameter）。
from torch.nn import functional as functional  # linear 接受我们自己查出来的权重。


def gather_codebook(book, indices):
    if book.ndim == 2:
        # ndim 是维度数。二维时每行有自己的码本，gather(1, ...) 用编号挑这一行里的列。
        # 例如某行码本是 [-0.5, 0.8]，这一行的编号是 [1, 0, 1]，查出来就是 [0.8, -0.5, 0.8]。
        return book.gather(1, indices)
    # 分组表：把连续输入列排成 [输出行, 组, 组内列]，各组查自己的表，再恢复权重矩阵形状。
    return book.gather(2, indices.reshape(*book.shape[:-1], -1)).reshape_as(indices)


def apply_codebook_delta(base, delta, bits):
    # 例如 W8 → W4：每 16 个连续的 W8 编码共享同一高四位，取这 16 个增量的均值作为 W4 增量。
    # reshape 只重新排列维度，不改变数值；-1 让 PyTorch 推算这一维的长度。mean(dim=-1) 沿最后一维求平均。
    delta = delta.float().reshape(delta.shape[0], 2 ** bits, -1).mean(dim=-1)
    # 基础码值可以因组而异；同一输出行的各组共享增量，None 插入组维以便广播。
    return base.float() + (delta[:, None, :] if base.ndim == 3 else delta)


class TrainableAnyPrecisionLinear(nn.Module):
    """Fixed prefix indices with a shared, differentiable codebook update."""

    def __init__(self, indices, codebooks, bias=None):
        super().__init__()  # 先初始化父类，使 PyTorch 能登记本层的参数。
        self.precisions = sorted(codebooks)  # 字典按键排序，例如得到 [2, 4, 8]。
        self.parent_bits = max(self.precisions)  # 保存的完整编号有几位。
        self.precision = self.parent_bits  # 本次计算用几位，初始选择最高位宽。
        if self.parent_bits > 8 or min(self.precisions) < 1:  # 用一个字节存编号，只接受 1 至 8 位。
            raise ValueError('Only 1 through 8 bit indices are supported.')
        if indices.ndim != 2 or indices.numel() == 0:  # numel 是元素数；每个权重占二维矩阵中的一格。
            raise ValueError('Indices must be a nonempty matrix.')
        if indices.min().item() < 0 or indices.max().item() >= 2 ** self.parent_bits:  # item 取单个数；如 W8 只能是 0～255。
            raise ValueError('Indices are outside the parent codebook.')
        self.out_features, self.in_features = indices.shape  # 每行算一个输出，每列对应一个输入特征。
        # buffer 是随层一起保存、一起移到 GPU 的数据，但不是优化器要学习的参数。
        self.register_buffer('indices', indices.to(torch.uint8))
        # [:-1] 去掉最后的码值维，留下 (输出行数,) 或 (输出行数, 组数)。这里的 prefix 指形状，不是索引高位。
        book_prefix = codebooks[self.parent_bits].shape[:-1]
        # 第一维要与输出行数相等；可选的第二维是组数，必须能把所有输入列均分。
        if (not book_prefix or book_prefix[0] != self.out_features or len(book_prefix) > 2
                or (len(book_prefix) == 2 and (not book_prefix[1] or self.in_features % book_prefix[1]))):
            raise ValueError('Invalid codebook groups.')
        for bits, values in codebooks.items():
            # bits 是字典的键，values 是该位宽的整张表。*book_prefix 展开前置维度；
            # 例如前置形状为 (512, 8) 时，W4 表的形状必须是 (512, 8, 16)。
            if values.shape != (*book_prefix, 2 ** bits):
                raise ValueError('Codebook shape does not match indices and precision.')
            # 基础表随模型保存，但优化器只更新下面的 FP32 参数 delta。
            self.register_buffer(f'base_lut{bits}', values.detach().clone())
        # Parameter 告诉 PyTorch：这个量可以学习。delta 从零开始，所以第一次查表时仍是基础码值。
        self.delta = nn.Parameter(codebooks[self.parent_bits].new_zeros(
            (self.out_features, 2 ** self.parent_bits), dtype=torch.float32))
        self.register_buffer('bias', None if bias is None else bias.detach().clone())  # 偏置是输出上额外加的常数；没有就存 None。

    def codebook(self, bits):
        # 有完整编号不等于有每种位宽的码本；先查键，再按名字取基础表，如 base_lut4。
        if bits not in self.precisions:
            raise ValueError(f'Unsupported precision: {bits}')
        return apply_codebook_delta(getattr(self, f'base_lut{bits}'), self.delta, bits)

    def forward(self, inputs):
        # 调用 layer(inputs) 时，PyTorch 会执行这个方法。先查出权重，再让每一行权重与输入做加权求和。
        # 每个权重只存一个最高位宽的索引；例如用 W4 时，取 W8 索引的高四位查表。
        indices = self.indices.long() >> (self.parent_bits - self.precision)
        weight = gather_codebook(self.codebook(self.precision), indices).to(inputs.dtype)
        updater = getattr(self, '_prefix_updater', None)  # 没装可选的编号更新器就得到 None，跳过梯度监听。
        if updater is not None and self.precision == updater.bits and weight.requires_grad:
            # hook 是在指定时机调用的函数。反向传播算出损失对 weight 的梯度时，把梯度交给 updater 收集。
            weight.register_hook(updater.accumulate)
        bias = None if self.bias is None else self.bias.to(inputs.dtype)
        return functional.linear(inputs, weight, bias)  # 对每个 token 做加权求和；如 [2,3] 乘权重行 [0.5,-0.2]，无偏置时得 0.4。


@torch.no_grad()
def protective_sibling_step(layer, bits, before, columns, apply=False, original=None):
    # 目标是贴近本次训练更新之前的值，不是原始 BF16 模型。默认只统计，不写回。
    if not 3 <= bits <= layer.parent_bits or before.shape != (layer.out_features, 1 << bits):
        raise ValueError('Invalid protective sibling codebook')
    after = layer.codebook(bits)  # 更新后的表；before 是更新前的二维码本。
    shift = layer.parent_bits - bits  # 如 W8 取 W3，需要去掉低 5 位。
    selected = layer.indices.index_select(1, columns)  # 第 1 维是列；留下所有行中指定列的完整编号。
    prefix = selected.long() >> shift  # 转成长整数再右移，得到当前位宽的编号。
    # 如果前面的位宽已经翻过位，仍用 original 中最初的编号查旧表，不让参照值跟着变。
    reference = before.gather(1, prefix if original is None else original.long() >> shift)
    # ^ 是按位异或。prefix ^ 1 只翻转最后一位，例如 100 变 101（兄弟编号）。
    # 比较更新后两个码值离旧权重有多远；只有兄弟编号更接近时，对应位置才记为 True。
    flips = (after.gather(1, prefix ^ 1) - reference).abs() < (after.gather(1, prefix) - reference).abs()
    eligible = flips.sum()  # True 按 1 计，得到值得翻转的格数。
    actual = eligible.new_zeros(())  # () 表示标量；没有写回时，实际改动数为零。
    if apply:
        # 翻转标记左移回完整编号中的目标位，再异或；index_copy_ 只写选中的列。
        layer.indices.index_copy_(1, columns, selected ^ (flips.byte() << shift))
        actual = (selected != layer.indices.index_select(1, columns)).sum()
    return eligible, actual


class ProtectiveOutProj:
    # 可选策略：注意力的 out_proj 将上下文信息投影回隐藏特征，下面优先保护输入较活跃的列。
    def __init__(self, model, fraction, interval, scope='out_proj'):
        if scope not in ('out_proj', 'all_quantized'):
            raise ValueError(f'Unknown protective scope: {scope}')
        self.layers = [module for name, module in model.named_modules()
                       # named_modules 给出名称和模块；按类型筛选，再按 scope 决定是否限于指定输出投影。
                       if isinstance(module, TrainableAnyPrecisionLinear)
                       and (scope == 'all_quantized' or name.endswith('linear_attn.out_proj'))]
        if not self.layers or not 0 < fraction <= 1 or interval < 1:
            raise ValueError(f'Protective flips require quantized layers in {scope}, a valid fraction and interval')
        if any(layer.precisions != list(range(2, 9)) for layer in self.layers):
            raise ValueError('Protective flips require W2 through W8 codebooks')
        self.fraction, self.interval = fraction, interval  # 选列的比例、重新选列的间隔；上面已检查范围和位宽。
        self.steps = self.total = self.positions_total = 0  # 已完成的有效步数、总翻位次数、累计改变的位置数。
        self.columns = {}  # 键是层对象，值是列号；不重新采样时继续用上次的列。
        self.handles = []  # 列表存的是撤销监听的凭据，不是输入数据；begin 里登记，finish 里注销。

    @torch.no_grad()
    def begin(self):
        # 每步先留下更新前的码本作对照；只有采样步才挂上 observe，让它在该层计算前读取输入。
        self.sample = self.steps % self.interval == 0  # % 取余数；间隔 3 时在步号 0、3、6… 采样。
        self.bits = range(3, 9)  # 包含 3 不含 9。从 W3 开始翻位，不改 W2 编号。
        # 两层字典：先按层，再按位宽，找到更新前的码本。
        self.before = {layer: {bits: layer.codebook(bits) for bits in self.bits} for layer in self.layers}
        if self.sample:
            self.energy = {layer: layer.delta.new_zeros(layer.in_features) for layer in self.layers}
            # 每层的能量向量每列一格，从零开始；下面传函数本身，等该层前向前再调用。
            for layer in self.layers:
                self.handles.append(layer.register_forward_pre_hook(self.observe))

    @torch.no_grad()
    def observe(self, layer, args):
        if layer.precision == 4:
            # args[0] 是输入张量。把批次、词位置合成一维后，每列仍代表一个输入特征。
            # square().sum(0) 将每列的值平方后累加，用来挑出本批输入中数值幅度较大的列。
            values = args[0].detach().reshape(-1, layer.in_features).float()
            self.energy[layer].add_(values.square().sum(0))

    # @ 是 Python 的装饰器语法，作用于下一行定义的函数。no_grad() 表示：调用 finish 时，
    # 不为里面的计算记录反向传播所需的步骤。这里按规则挑列、改编号，不需要求梯度。
    # 它不是“禁止修改数据”：下面仍会写回 indices，退出方法后也会恢复之前的梯度记录状态。
    @torch.no_grad()
    def finish(self, finite):
        for handle in self.handles:
            handle.remove()  # 从层上卸掉监听，避免下一步又观察一遍。
        self.handles.clear()  # 凭据用完后清空列表；只清列表不能卸载监听。
        stats = {}  # 本步采样指标，用文字键区分位宽。
        changed = 0  # 一个位置翻两位，记两次。
        positions = 0  # 同一位置最终变了几位，都只算一个位置。
        dist = torch.distributed  # 多进程通信接口。
        if finite:  # 调用方确认本步数值有效才改编号；上面的清理始终执行。
            for layer in self.layers:
                if self.sample:
                    energy = self.energy[layer]
                    if dist.is_initialized():
                        # 多个训练进程一起算时，先把各自的能量按列相加，让大家选到相同的列。
                        dist.all_reduce(energy)
                    if not energy.isfinite().all() or energy.max() <= 0:
                        # 含无穷、非数值或所有列能量均为零时无法可靠排名。
                        raise RuntimeError('Missing or invalid W4 out_proj activations')
                    count = max(1, int(layer.in_features * self.fraction))
                    # 比例向下取整但至少选一列；argsort 返回列号，降序取前 count 个，同分保持原顺序。
                    self.columns[layer] = energy.argsort(descending=True, stable=True)[:count].contiguous()
                columns = self.columns[layer]
                original = layer.indices.index_select(1, columns)  # 复制翻位前的编号作参照。
                if self.sample:
                    stats['sample_positions'] = stats.get('sample_positions', 0) + layer.out_features * len(columns)
                for bits in self.bits:
                    # 依次处理 W3 至 W8，每次写入一位；其他位不动。
                    eligible, actual = protective_sibling_step(layer, bits, self.before[layer][bits], columns,
                                                              apply=True, original=original)
                    changed += int(actual)
                    if self.sample:
                        key = f'sample_w{bits}_eligible'  # 如 sample_w4_eligible；首次用 get(key, 0) 从零计数。
                        stats[key] = stats.get(key, 0) + int(eligible)
                # 一个位置可能在多个位宽发生翻转。changed 数翻转次数，positions 数最终编号不同的位置数。
                positions += int((original != layer.indices.index_select(1, columns)).sum())
            self.steps += 1
            self.total += changed
            self.positions_total += positions
        self.before = self.energy = None  # 放掉本步快照和能量，但保留列号给下一个有效步。
        return dict(stats, flips=changed, flips_total=self.total, positions_changed=positions,
                positions_changed_total=self.positions_total)


@torch.no_grad()
def reassign_bf16_indices(layer, target, chunk_rows=128, *, preserve_w2=False):
    # target 是原模型的权重；* 表示 preserve_w2 必须写成具名参数。两张矩阵要能逐位置比对。
    if layer.precisions != list(range(2, 9)) or target.shape != layer.indices.shape:
        raise ValueError('Hierarchical reassignment requires all codebooks W2 through W8 and matching targets.')
    changed = 0
    # 交替训练时，优化器先更新 delta；这里固定更新后的码本，按原始 BF16 权重重新选索引。
    books = {bits: layer.codebook(bits) for bits in range(3 if preserve_w2 else 2, 9)}
    # 每一块只处理一部分输出行，以减少临时张量；最后一块不足 chunk_rows 行时止于矩阵末尾。
    for start in range(0, layer.out_features, chunk_rows):
        stop = min(start + chunk_rows, layer.out_features)
        reference = target[start:stop].to(device=layer.indices.device, dtype=torch.float32)  # 仅移动这块参考权重，用 FP32 比距离。
        if not torch.isfinite(reference).all():
            raise ValueError('Nonfinite BF16 reference weights.')
        original = layer.indices[start:stop]
        if preserve_w2:
            # 保留旧索引的高两位。保护的是 W2 条目编号，不是该条目经过优化器更新后的数值。
            indices = original.long() >> 6
        else:
            # 不保护 W2 时，每个权重先在四个 W2 码值中选与参考权重最接近的一个。
            book = books[2][start:stop]
            indices = torch.zeros_like(reference, dtype=torch.long)  # 每格先试编号 0。
            best = (gather_codebook(book, indices) - reference).square()  # 每格各自记录最小误差，不是全层只留一个数。
            for candidate in range(1, 4):
                error = (gather_codebook(book, torch.full_like(indices, candidate)) - reference).square()  # 整块一起试下一个 W2 编号。
                better = error < best  # 布尔矩阵：在哪些位置，新编号比之前的更好？
                indices = torch.where(better, candidate, indices)  # 只在 True 的格子换编号。
                best = torch.minimum(best, error)  # 编号换了，对应的最小误差也要更新。
        for bits in range(3, 9):
            # 在已选前缀后补一位：例如 10 只比较 100 和 101，不在所有 W8 条目中做全局搜索。
            book = books[bits][start:stop]
            left = indices * 2  # 二进制末尾补 0；left+1 是末尾补 1 的另一个孩子。
            error_left = (gather_codebook(book, left) - reference).square()
            error_right = (gather_codebook(book, left + 1) - reference).square()
            # 只有右子码的平方误差严格更小时才选右边；平局选左边。
            indices = left + (error_right < error_left).long()
        if preserve_w2 and not torch.equal(original.long() >> 6, indices >> 6):
            raise RuntimeError('Hierarchical reassignment changed a protected W2 prefix.')
        changed += (original != indices).sum().item()  # 写回之前统计，否则旧编号就被覆盖了。
        # original 是当前行块的视图，写回 W8 索引后，W2 到 W7 都由它的高位推导。
        original.copy_(indices.to(torch.uint8))
    return changed


class BF16HierarchicalReassigner:
    # BF16 是一种 16 位浮点格式。这里从磁盘读取原模型的权重，当作重新挑编号时的参考答案。
    def __init__(self, model, model_path):
        import json  # 解析分片索引里的“权重名 → 文件名”映射。
        import re  # 从模块名里提取层号和投影名。
        from safetensors import safe_open  # 按名字读取模型文件中的张量。

        model_path = Path(model_path)  # 原始模型目录，不是量化缓存目录。
        index_path = model_path / 'model.safetensors.index.json'  # 原模型分片保存时，用索引找到权重所在的文件。
        if index_path.is_file():
            weight_map = json.loads(index_path.read_text())['weight_map']  # 先读文本，再解析成 Python 字典。
        else:
            with safe_open(model_path / 'model.safetensors', framework='pt', device='cpu') as reader:
                weight_map = dict.fromkeys(reader.keys(), 'model.safetensors')  # 单文件时，每个权重名都指向同一个文件。
            self.targets = []  # 存 (量化层, 原始权重) 配对，供后面反复使用。
        for name, module in model.named_modules():
            if not isinstance(module, TrainableAnyPrecisionLinear):
                continue  # 跳过嵌入层等不需要重选编号的模块。
            match = re.search(r'\.layers\.(\d+)\.(.+)$', name.replace('_fsdp_wrapped_module.', ''))
            if match is None:
                raise ValueError(f'Cannot identify BF16 projection: {name}')
            suffix = f'.layers.{match.group(1)}.{match.group(2)}.weight'  # 上面的正则先忽略分布式包装名，再抓取层号和投影名。
            reference_key = 'model.language_model' + suffix  # 拼成磁盘上原始权重的完整名字。
            keys = [reference_key] if reference_key in weight_map else []  # 找不到就留空，下面报错，不猜别层的权重。
            if len(keys) != 1:
                raise ValueError(f'Expected one BF16 reference for {name}')
            key = keys[0]
            with safe_open(model_path / weight_map[key], framework='pt', device='cpu') as reader:
                target = reader.get_tensor(key).to(torch.bfloat16)  # 长期保存在 CPU，比较时才逐块送往层所在的设备。
            if target.shape != module.indices.shape:
                raise ValueError(f'BF16 reference shape mismatch for {name}')
            self.targets.append((module, target))
        if not self.targets:
            raise ValueError('No quantized projections for hierarchical reassignment.')

    def step(self, *, preserve_w2=False):
        # 对每个层和参考矩阵运行重选函数，sum 汇总改变的权重位置数。
        return sum(reassign_bf16_indices(module, target, preserve_w2=preserve_w2)
                   for module, target in self.targets)


class FixedPrefixUpdater:
    """PV-style Adam projection with a fixed W2 prefix, not an AQLM reproduction."""

    def __init__(self, layer, state, bits=4, lr=1e-4, trust_ratio=1e-3, max_fraction=0.01):
        # W4 提供梯度，W8 提供候选完整编号，W2 前缀不许变；所以先检查这三种表。
        if layer.parent_bits != 8 or bits != 4 or 2 not in layer.precisions:
            raise ValueError('Fixed-prefix updates require W2/W4/W8 codebooks.')
        if not 0 < trust_ratio <= 1 or not 0 < max_fraction <= 1 or lr <= 0:
            raise ValueError('Invalid fixed-prefix update limits.')
        self.layer, self.state, self.bits = layer, state, bits
        # lr 控制提议的步长，trust_ratio 限制整层相对变化，max_fraction 限制能改的位置数。
        self.lr, self.trust_ratio, self.max_fraction = lr, trust_ratio, max_fraction
        self.gradient = None

    def accumulate(self, gradient):
        # detach 取出数值而不跟踪它是怎样算出来的；同一步内多次收到的梯度要累加，而不是覆盖。
        gradient = gradient.detach().float()
        self.gradient = gradient.clone() if self.gradient is None else self.gradient + gradient

    @torch.no_grad()
    def step(self):
        layer = self.layer
        gradient = self.gradient  # 取走本步由权重 hook 累加的梯度。
        self.gradient = None  # 清空收集槽，下次反向传播从头累加；局部变量 gradient 仍保留本步值。
        if gradient is None or not torch.isfinite(gradient).all():
            raise ValueError('Missing or nonfinite W4 index gradient.')
        state = self.state
        state['step'] = state.get('step', 0) + 1  # 首次没有 step 键，从第 1 次更新算起。
        if 'mean' not in state:
            state['mean'] = torch.zeros_like(gradient)
            state['variance'] = torch.zeros_like(gradient)  # 和 mean 一样逐位置记录；实际保存的是梯度平方的移动平均。
        mean, variance = state['mean'], state['variance']
        # 下划线结尾的 mul_、add_ 会直接修改原张量。这里分别积累梯度和梯度平方的移动平均，
        # 再用它们估计 W4 权重该往哪里调整，得到下面的目标值 target。
        mean.mul_(0.9).add_(gradient, alpha=0.1)
        variance.mul_(0.999).addcmul_(gradient, gradient, value=0.001)
        # 初值为零会使前几步的平均值偏小，两个 1-系数**步数用于校正；1e-8 防止除零。
        direction = (mean / (1 - 0.9 ** state['step'])) / (
            (variance / (1 - 0.999 ** state['step'])).sqrt() + 1e-8)
        indices = layer.indices.long()
        book4, book8 = layer.codebook(4), layer.codebook(8)
        old4 = book4.gather(1, indices >> 4)  # 原编号的高四位决定 W4 权重。
        old8 = book8.gather(1, indices)  # 同一个位置，完整编号决定 W8 权重。
        target = old4 - self.lr * direction  # 希望 W4 权重走向的浮点值，不一定有编号精确表示它。
        candidate = indices.clone()  # 在副本上搜索，不提前修改模型。
        best_error = (old4 - target).square()
        # 例如 10110101 先右移六位得到 10，再左移六位得到 10000000。
        # 后续只试低六位的 64 种组合，因此最高两位（W2 的编号）始终不变。
        prefix = (indices >> 6) << 6
        for suffix in range(64):
            proposed = prefix + suffix  # 每格保留自己的高两位，同时尝试同一个六位后缀。
            value4 = book4.gather(1, proposed >> 4)
            value8 = book8.gather(1, proposed)
            error = (value4 - target).square()
            better = error < best_error
            # W4 误差相同时，优先选 W8 变化较小的编号。& 和下面的 | 都对每个位置分别判断。
            tied = (error == best_error) & ((value8 - old8).abs() <
                (book8.gather(1, candidate) - old8).abs())
            candidate = torch.where(better | tied, proposed, candidate)
            best_error = torch.minimum(best_error, error)
        change4 = book4.gather(1, candidate >> 4) - old4
        change8 = book8.gather(1, candidate) - old8
        eligible = (candidate != indices) & (best_error < (old4 - target).square())  # 必须换了编号且 W4 误差严格改善。
        selected = torch.nonzero(eligible.flatten(), as_tuple=False).flatten()  # 把二维格子排成一列，提取符合条件的位置号。
        if selected.numel():
            order = torch.argsort(direction.abs().flatten()[selected], descending=True, stable=True)
            # 调整方向绝对值大的优先；按全层元素数计算配额，有候选时至少允许一个进入预算检查。
            selected = selected[order[:max(1, int(indices.numel() * self.max_fraction))]]
            # 按优先级排列后，cumsum 算出“改前 1 个、前 2 个、前 3 个……”各自的累计代价。
            # W4 和 W8 都没超出预算的修改，才会真正写回。
            cost4 = change4.flatten()[selected].square().cumsum(0)
            cost8 = change8.flatten()[selected].square().cumsum(0)
            allowed = ((cost4 <= self.trust_ratio ** 2 * old4.square().sum()) &
                       (cost8 <= self.trust_ratio ** 2 * old8.square().sum()))
            selected = selected[allowed]
        updated = indices.clone().flatten()  # 用一维位置号在副本中写入。
        updated[selected] = candidate.flatten()[selected]  # 没过预算的格子保留原编号。
        updated = updated.reshape_as(indices)  # 恢复 [输出行, 输入列]。
        assert torch.equal(updated >> 6, indices >> 6)  # 写回前核对所有位置的 W2 前缀。
        actual4 = book4.gather(1, updated >> 4) - old4
        actual8 = book8.gather(1, updated) - old8
        # 写回后报告真实改动：norm 衡量整层变化量，除以原权重的 norm 得相对变化，clamp_min 防止分母为零。
        layer.indices.copy_(updated.to(torch.uint8))
        return {
            'changed': selected.numel(),
            'relative_w4': (actual4.norm() / old4.norm().clamp_min(1e-12)).item(),
            'relative_w8': (actual8.norm() / old8.norm().clamp_min(1e-12)).item(),
        }


def install_trainable_qwen(model, cache_path, precisions=(4, 8)):
    """Install cached Qwen projections, accepting complete or legacy MLP-only caches."""
    cache_path = Path(cache_path)
    precisions = list(precisions)  # 转成列表，后续据此读取各位宽的表。
    # 如 lut_8：跳过名字前四个字符，把剩下的 8 转为整数，得到缓存实际提供的位宽。
    available = sorted(int(path.name[4:]) for path in cache_path.glob('lut_*'))
    if not available or not precisions or not set(precisions).issubset(available):
        # 缓存和请求都不能为空；请求必须是已有位宽的子集。
        raise ValueError('Requested precisions are missing from the quantization cache.')
    parent_bits = max(available)
    if parent_bits not in precisions:
        raise ValueError('Include the parent precision to define the shared codebook.')
    if model.config.model_type != 'qwen3_5':
        raise ValueError('This installer supports the Qwen3.5 adaptation only.')
    layers = model.model.language_model.layers  # 遍历 Qwen 语言部分的网络块，而不是视觉部分。
    replacements = []  # 所有检查通过后才动原模型，暂存 (父模块, 属性名, 新层)。
    coverage = set()  # 用布尔值记录覆盖类型，防止有些层只量化 MLP，有些层还量化注意力。
    for layer_index, layer in enumerate(layers):
        # enumerate 同时给出层号和层对象。weights 目录存编号，lut_位宽 目录存各投影的数值表。
        indices = torch.load(cache_path / 'weights' / f'l{layer_index}.pt', weights_only=False)
        luts = {bits: torch.load(cache_path / f'lut_{bits}' / f'l{layer_index}.pt',
                                 weights_only=False) for bits in precisions}
        mlp_keys = {f'mlp.{name}' for name in ('gate_proj', 'up_proj', 'down_proj')}  # 前馈网络里的门控、升维和降维投影。
        # Qwen 的线性注意力块与普通自注意力块有不同投影名；根据层对象实际具备的属性选择。
        attention_keys = ({f'linear_attn.{name}' for name in ('in_proj_qkv', 'in_proj_z', 'out_proj')}
                          if hasattr(layer, 'linear_attn') else
                          {f'self_attn.{name}' for name in ('q_proj', 'k_proj', 'v_proj', 'o_proj')})
        keys = set(indices)  # 这里只比较字典的键（投影名），不比较张量内容。
        if keys not in (mlp_keys, mlp_keys | attention_keys):
            raise ValueError(f'Incomplete or unsupported projection coverage in layer {layer_index}: {sorted(keys)}')
        coverage.add(keys == mlp_keys)
        if len(coverage) != 1:
            raise ValueError('Mixed MLP-only and full-projection layers in the cache.')
        if any(set(book) != keys for book in luts.values()):
            # 每个位宽都得给同一批投影提供码本，否则某一层会有编号却没法查表。
            raise ValueError(f'Codebook/index module mismatch in layer {layer_index}.')
        for key in indices:
            parent_path, name = key.rsplit('.', 1)  # 从右拆一次，如 mlp.up_proj 拆成 mlp 和 up_proj。
            parent = layer.get_submodule(parent_path)  # 找到容纳投影的子模块。
            original = getattr(parent, name)  # 读取原线性层，用它核对尺寸并保留偏置。
            index = torch.as_tensor(indices[key])  # 转成 PyTorch 能按维度操作的张量。
            if index.shape != (original.out_features, 1, original.in_features):
                raise ValueError(f'Unsupported index shape for layer {layer_index} {key}.')
            codebooks = {bits: torch.as_tensor(luts[bits][key]).squeeze(1) for bits in precisions}
            # squeeze(1) 仅在该维长度为 1 时去掉它；index[:, 0, :] 去掉编号矩阵中已验证为 1 的维度。
            replacement = TrainableAnyPrecisionLinear(index[:, 0, :], codebooks, original.bias)
            replacements.append((parent, name, replacement.to(original.weight.device)))
    # 顺序很重要：先冻结原模型，再装入新层。这样原参数不求梯度，新层的 delta 仍然可训练。
    model.requires_grad_(False)
    for parent, name, replacement in replacements:
        setattr(parent, name, replacement)  # 相当于 parent.up_proj = 新层，下一次前向就会调用它。
    return model


@contextmanager
def student_precision(model, bits):
    """Keep this context active through backward when using checkpointing."""
    # 用法：with student_precision(model, 4): 在这个代码块里使用 W4。
    # 执行到 yield 时轮到 with 块运行；离开块时（即使报错）也会执行 finally，恢复各层原来的位宽。
    modules = [module for module in model.modules() if isinstance(module, TrainableAnyPrecisionLinear)]
    if not modules or any(bits not in module.precisions for module in modules):
        raise ValueError(f'No compatible trainable student at precision {bits}.')
    previous = [module.precision for module in modules]  # 各层分别记下原位宽，不假设所有层相同。
    try:
        for module in modules:
            module.precision = bits  # 改的是下次查哪张表，不是重新量化一遍。
        yield model  # 暂停在这里运行调用者的 with 块；若反向需要重算前向，也应在块内做 backward。
    finally:
        for module, precision in zip(modules, previous):  # zip 将每个层和它自己的旧位宽配对。
            module.precision = precision