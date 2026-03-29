from datetime import datetime


def format_number(num):
    return f"{num:.6f}".rstrip("0").rstrip(".") if "." in f"{num:.6f}" else f"{num:.6f}"


def print_with_time(*args, **kwargs):
    """Custom print_with_time function that prepends the current time with month, date, and time."""
    current_time = datetime.now().strftime("%m-%d %H:%M:%S")
    print(f"[{current_time}]", *args, **kwargs)


def print_model_named_parameters(model):
    for name, param in model.named_parameters():
        print_with_time(name, param.shape)

    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print_with_time(f"Total trainable parameters: {total_params}")


def pretty_print_dict(d, indent=0):
    """replace all _ with space and capitalize the first letter"""
    my_str = ""
    for key, value in d.items():
        formatted_key = key.replace("_", " ").title().replace("Mp2", "MP2")
        my_str += " " * indent + formatted_key + ": " + format_number(value) + "\n"
    return my_str
