import e3nn.o3 as o3
import torch
import cuequivariance as cue


class reshape_irreps(torch.nn.Module):
    def __init__(self, irreps: o3.Irreps) -> None:
        super().__init__()
        self.irreps = o3.Irreps(irreps)
        self.dims = []
        self.muls = []
        for mul, ir in self.irreps:
            d = ir.dim
            self.dims.append(d)
            self.muls.append(mul)

    def forward(self, tensor: torch.Tensor) -> torch.Tensor:
        ix = 0
        out = []
        if tensor.ndim == 4:
            batch, n_mos, n_atoms, n_features = tensor.shape
            for mul, d in zip(self.muls, self.dims):
                field = tensor[
                    :, :, :, ix : ix + mul * d
                ]  # [batch, sample, mul * repr]
                ix += mul * d
                field = field.reshape(batch, n_mos, n_atoms, mul, d)
                out.append(field)
            return torch.cat(out, dim=-1)
        elif tensor.ndim == 2:
            batch, n_features = tensor.shape
            for mul, d in zip(self.muls, self.dims):
                field = tensor[:, ix : ix + mul * d]  # [batch, sample, mul * repr]
                ix += mul * d
                field = field.reshape(batch, mul, d)
                out.append(field)
            return torch.cat(out, dim=-1)


class re_reshape_irreps(torch.nn.Module):
    def __init__(self, irreps: o3.Irreps) -> None:
        super().__init__()
        self.irreps = o3.Irreps(irreps)
        self.dims = []
        self.muls = []
        for mul, ir in self.irreps:
            d = ir.dim
            self.dims.append(d)
            self.muls.append(mul)

    def forward(self, tensor: torch.Tensor) -> torch.Tensor:
        ix = 0
        out = []
        if tensor.ndim == 5:
            batch, n_mos, n_atoms, n_features, irreps_dim = tensor.shape
            for mul, d in zip(self.muls, self.dims):
                field = tensor[:, :, :, :, ix : ix + d]  # [batch, sample, mul * repr]
                ix += d
                field = field.reshape(batch, n_mos, n_atoms, mul * d)
                out.append(field)
            return torch.cat(out, dim=-1)
        elif tensor.ndim == 3:
            batch, n_features, irreps_dim = tensor.shape
            for mul, d in zip(self.muls, self.dims):
                field = tensor[:, ix : ix + d]  # [batch, sample, mul * repr]
                ix += d
                field = field.reshape(batch, mul * d)
                out.append(field)
            return torch.cat(out, dim=-1)


def norms_per_l(irreps, f_in):
    # NOTE: Should first use reshape_irreps to reshape f_in if we want norms for each channel individually
    i = 0
    norms = []
    for _, ir in irreps:
        norms += [f_in[..., i : i + ir.dim].norm(dim=-1)]
        i += ir.dim
    return torch.stack(norms, dim=-1)


def get_n_elements_per_l(irreps):
    if type(irreps) == cue.Irreps:
        return [(2 * i + 1) * irreps.muls[i] for i in range(len(irreps.muls))]
    else:
        return [(2 * i + 1) * irreps.ls.count(i) for i in range(max(irreps.ls) + 1)]


def get_n_channels_per_l(irreps):
    if type(irreps) == cue.Irreps:
        return [irreps.muls[i] for i in range(len(irreps.muls))]
    else:
        return [irreps.ls.count(i) for i in range(max(irreps.ls) + 1)]


def get_mid_and_instructions(irreps_in, irreps_edge_attr, irreps_out, trainable=True):
    irreps_mid = []
    instructions = []
    for i, (mul, ir_in) in enumerate(irreps_in):
        for j, (_, ir_edge) in enumerate(irreps_edge_attr):
            for ir_out in ir_in * ir_edge:
                if ir_out in irreps_out:
                    k = len(irreps_mid)
                    irreps_mid.append((mul, ir_out))
                    instructions.append((i, j, k, "uvu", trainable))
    irreps_mid = o3.Irreps(irreps_mid)
    irreps_mid, p, _ = irreps_mid.sort()
    instructions = [
        (i_1, i_2, p[i_out], mode, train)
        for i_1, i_2, i_out, mode, train in instructions
    ]
    return irreps_mid, instructions


def get_mid_and_instructions_uuu(irreps_in1, irreps_in2, filter_ir_out, trainable=True):
    out = []
    instr = []
    for i, ((mul, ir_1), (mul_2, ir_2)) in enumerate(zip(irreps_in1, irreps_in2)):
        assert mul == mul_2
        for ir in ir_1 * ir_2:
            if filter_ir_out is not None and ir not in filter_ir_out:
                continue

            i_out = len(out)
            out.append((mul, ir))
            instr += [(i, i, i_out, "uuu", trainable)]

    return out, instr


def irreps_union(irreps1, irreps2):
    irrep_union = ""
    for mul1, ir1 in irreps1:
        for mul2, ir2 in irreps2:
            if ir1 != ir2:
                continue
            else:
                irrep_union += f"{mul2}x{ir2} + "
    return irrep_union[:-3]


def _mul_dim_pairs(irreps):
    if type(irreps) == cue.Irreps:
        return [(mul, 2 * l + 1) for l, mul in enumerate(irreps.muls) if mul > 0]
    return [(mul, ir.dim) for mul, ir in irreps]


def convert_layout(
    features: torch.Tensor, irreps, source: str, target: str
) -> torch.Tensor:
    if source == target:
        return features
    if source not in {"mul_ir", "ir_mul"} or target not in {"mul_ir", "ir_mul"}:
        raise ValueError(f"Unsupported layout conversion: {source} -> {target}")

    pieces = []
    start = 0
    for mul, d in _mul_dim_pairs(irreps):
        width = mul * d
        block = features[..., start : start + width]
        start += width
        if source == "mul_ir" and target == "ir_mul":
            block = block.reshape(*block.shape[:-1], mul, d).transpose(-1, -2)
        else:  # ir_mul -> mul_ir
            block = block.reshape(*block.shape[:-1], d, mul).transpose(-1, -2)
        pieces.append(block.reshape(*block.shape[:-2], width))

    return torch.cat(pieces, dim=-1) if pieces else features
