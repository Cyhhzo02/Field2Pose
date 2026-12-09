"""Data loaders for the HouseCat6D and CAMERA + REAL protocols."""

from torch.utils.data import DataLoader


def training_loaders(cfg, workers=None):
    data = cfg.train_dataset
    options = dict(shuffle=data.shuffle, drop_last=data.drop_last, pin_memory=data.pin_memory)
    if data.dataset_name == "housecat6d":
        from provider.housecat6d import HouseCat6DTrainingDataset

        dataset = HouseCat6DTrainingDataset(
            data.image_size, data.sample_num, data.dataset_dir,
            seq_length=data.seq_length, img_length=data.img_length,
            threshold=data.outlier_th,
        )
        return [DataLoader(
            dataset, batch_size=data.batchsize,
            num_workers=data.num_workers if workers is None else workers, **options
        )]

    from provider.nocs import TrainingDataset

    loaders = []
    for domain, batch_size, num_workers in (
        ("syn", data.syn_bs, data.syn_num_workers),
        ("real_withLabel", data.real_bs, data.real_num_workers),
    ):
        dataset = TrainingDataset(
            data.image_size, data.sample_num, data.dataset_dir, domain,
            num_img_per_epoch=data.num_mini_batch_per_epoch * batch_size,
            threshold=data.outlier_th,
        )
        loaders.append(DataLoader(
            dataset, batch_size=batch_size,
            num_workers=num_workers if workers is None else workers, **options
        ))
    return loaders


def evaluation_loader(cfg, workers=None):
    data = cfg.test_dataset
    if data.dataset_name == "housecat6d":
        from provider.housecat6d import HouseCat6DTestDataset

        dataset = HouseCat6DTestDataset(
            data.img_size, data.sample_num, data.dataset_dir, split=data.split,
            sample_seed=getattr(data, "sample_seed", None),
        )
    else:
        from provider.nocs import TestDataset

        dataset = TestDataset(
            data.img_size, data.sample_num, data.dataset_dir,
            data.dataset_name,
        )
    if not len(dataset):
        raise FileNotFoundError(f"No evaluation frames under {data.dataset_dir}")
    return DataLoader(dataset, batch_size=1, num_workers=data.num_workers if workers is None else workers)
