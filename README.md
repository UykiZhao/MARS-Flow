# MARS-Flow

## Setup

```sh
git clone https://github.com/UykiZhao/MARS-Flow.git
cd MARS-Flow
python -m pip install -r requirements.txt
```

## Prepare the data

Download the Shanghai entry and exit counts from the [MetroFlow data deposit](https://doi.org/10.6084/m9.figshare.28844942). Use the CSV with columns `date,timeslot,station,inFlow,outFlow`.

```sh
python -m scripts.prepare_data \
  --input /path/to/entry_exit.csv \
  --output data/metroflow.npz
```

## Run with the reference GRU

```sh
python -m scripts.train_backbone --config configs/mars_flow.yaml
python train.py --config configs/mars_flow.yaml
python evaluate.py --config configs/mars_flow.yaml
```

## Run with AGCRN

```sh
mkdir -p third_party
git clone https://github.com/LeiBAI/AGCRN.git third_party/AGCRN
git -C third_party/AGCRN checkout 7fbbf2a

python -m scripts.train_agcrn_backbone --config configs/agcrn_shanghai.yaml \
  --seed 1 --checkpoint checkpoints/agcrn_shanghai_seed1.pt
python train.py --config configs/agcrn_shanghai.yaml --seed 1 \
  --backbone-checkpoint checkpoints/agcrn_shanghai_seed1.pt \
  --checkpoint checkpoints/mars_flow_agcrn_shanghai_seed1.pt
python evaluate.py --config configs/agcrn_shanghai.yaml \
  --checkpoint checkpoints/mars_flow_agcrn_shanghai_seed1.pt
```
