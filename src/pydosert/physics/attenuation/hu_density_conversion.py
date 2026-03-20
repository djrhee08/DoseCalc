import torch

def convert_HU_to_density(
        hu_tensor: torch.Tensor, 
        lut_table: torch.Tensor = torch.Tensor(
            [
                [-99999999, 0.00121],
                [-1000, 0.00121],  # TODO: Added for safety
                [-985.1, 0.00121],
                [-704.5, 0.29],
                [-549.5, 0.46],
                [-92.7, 0.942],
                [-25.7, 0.988],
                [0, 1.000],
                [3.8, 1.017],
                [88.4, 1.104],
                [238.7, 1.147],
                [246.9, 1.153],
                [480.6, 1.333],
                [864.3, 1.56],
                [1278.6, 1.823],
                [3734.7, 4.51],
                [99999999, 4.51],
            ]
        )):
    """
    Interpolates HU values to densities using a lookup table (LUT).

    Args:
        hu_tensor (torch.Tensor): Tensor of HU values [B, M, N] (can be any shape).
    Returns:
        torch.Tensor: Tensor of the same shape as hu_tensor.
    """
    lut_table = lut_table.to(hu_tensor.dtype).to(hu_tensor.device)

    x = lut_table[:, 0].contiguous()  # HU values
    y = lut_table[:, 1].contiguous()  # Densities

    # Clamp hu_tensor to bounds of LUT to avoid out-of-range interpolation
    hu_tensor_clamped = hu_tensor.clamp(min=x.min().item(), max=x.max().item())

    # Perform 1D linear interpolation
    indices = torch.searchsorted(x, hu_tensor_clamped, right=True)
    indices = indices.clamp(min=1, max=len(x) - 1)

    x0 = x[indices - 1]
    x1 = x[indices]
    y0 = y[indices - 1]
    y1 = y[indices]

    # Linear interpolation formula
    slope = (y1 - y0) / (x1 - x0)
    interpolated = y0 + slope * (hu_tensor_clamped - x0)

    return interpolated
