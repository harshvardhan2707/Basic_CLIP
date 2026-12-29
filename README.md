# Basic CLIP

A small version of CLIP in PyTorch. It trains an image encoder and a text encoder together, so that photos and their captions end up close to each other. The encoder layers are PyTorch's `nn.TransformerEncoder`.

- `Vision_Encoder.py` and `Text_Encoder.py`: the two encoders
- `Model.py`: similarity scores with a learned temperature
- `train.py`: contrastive training on COCO captions

## Train

The caption files are JSON: `{"image.jpg": ["caption 1", "caption 2"]}`.

```bash
python train.py --project_name clip --images_path path/to/images --train_json_path train.json --test_json_path test.json \
  --tokenizer gpt2 --block_size 64 --optimizer adamw --learning_rate 1e-4 --epochs 30 \
  --image_shape 224 224 --patch_shape 16 16 --channels 3 --num_workers 4
```

Needs a Weights & Biases login. There is no evaluation yet.

## Fixes, December 2026

- The caption embedding comes from the last real token. Before, it came from the first token, which could not see the rest of the caption.

Models trained before these fixes should be trained again.
