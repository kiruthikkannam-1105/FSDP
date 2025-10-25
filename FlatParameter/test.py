# test_flatparameter.py
import torch
from py_flatparameter import FlatParameter, ParamMeta, Dtype

def main():
    # Create a simple tensor
    tensor = torch.randn(4, 4, dtype=torch.float32, requires_grad=True)
    print("Original Tensor:")
    print(tensor)

    # Generate ParamMeta list for each row (or parameter slice)
    param_metas = []
    offset = 0
    for i, row in enumerate(tensor):
        num_ele = row.numel()
        pm = ParamMeta()  # default constructor
        pm.name = f"param{i}"
        pm.shape = list(row.shape)
        pm.offset = offset
        pm.num_ele = num_ele
        param_metas.append(pm)
        offset += num_ele

    total_size = tensor.numel()

    # Wrap the tensor with FlatParameter (default dtype = Float32)
    flat_param = FlatParameter.create_float32(param_metas, total_size)

    print("\nFlatParameter Info:")
    print(f"Number of ParamMeta entries: {len(param_metas)}")
    print(f"Total size: {total_size}")

    # Access the flattened data (from full_param_buffer)
    flat_data = flat_param.get_full_parameter()
    print("\nFlattened Data:")
    print(flat_data)

    # Modify the flat parameter (simulating an update)
    flat_param.get_full_parameter().copy_(flat_data * 2.0)
    print("\nUpdated FlatParameter Data:")
    print(flat_param.get_full_parameter())

    # Prepare param views for access by name
    flat_param.prepare_param_views_for_shard()

    # Convert back to original shape using views
    unflat_data = torch.stack([flat_param.view(f"param{i}") for i in range(tensor.size(0))])
    print("\nUnflattened Tensor (via views):")
    print(unflat_data)

    # Dummy backward to check gradients
    loss = unflat_data.sum()
    loss.backward()
    print("\nGradients of original tensor:")
    print(tensor.grad)

if __name__ == "__main__":
    main()
