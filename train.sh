export CUDA_VISIBLE_DEVICES=0
python -m src.main +experiment=re10k \
data_loader.train.batch_size=12 \
wandb.mode=disabled \
wandb.name=meshsplat_training \
hydra.run.dir=outputs/meshsplat_training