from cus_datasets.ucf.load_data import build_ucf_dataset
from cus_datasets.ucf_custom.load_data import build_ucf_custom_dataset


def build_dataset(config, phase):
    dataset = config['dataset']

    if dataset == 'ucf':
        return build_ucf_dataset(config, phase)
    elif dataset == 'ucf_custom':
        return build_ucf_custom_dataset(config, phase)
    