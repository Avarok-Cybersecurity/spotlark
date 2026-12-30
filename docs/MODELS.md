# Which model, and what its licence allows

Checked 2026-12-29. This is a reading of the published terms, not legal advice.

## Chosen for the measurement: D-FINE-N (COCO)

- Weight file: `model.safetensors` in `ustc-community/dfine-nano-coco` on Hugging Face, revision
  `066438d3d8f0da137a37b38fdf3368fd4afceced`, 15 MB. The model card says Apache-2.0 and names COCO as the
  training data. The file format holds only numbers, no code.
- Code: `Peterande/D-FINE`, Apache-2.0. Published accuracy 42.8 mAP on COCO val2017.
- Detector training data: COCO train2017. COCO's terms put the annotations under CC BY 4.0 and say the consortium
  does not own the images; use of the images must follow Flickr's terms.
- The backbone starts from the PP-HGNetV2-B0 "stage 1" weights (the URL is in D-FINE's backbone file).
  PaddleClas, Apache-2.0, says those were distilled on ImageNet-1k plus pictures mined from ImageNet-22k.
- ImageNet's terms of access allow its pictures "only for non-commercial research and educational purposes".
  They bind whoever downloads the pictures. Whether they reach weights trained on them is not settled, and neither
  PaddleClas nor D-FINE says anything about it. **This is an open question, not a clearance.**

## Not chosen: RF-DETR Nano

- `Roboflow/rf-detr-nano`: Apache-2.0 on the card and in the project README; 48.4 mAP at 384x384; 122 MB.
- The model card names only COCO. The paper (arXiv 2511.09554) describes pretraining on Objects365 as well.
- Objects365 puts its annotations under CC BY 4.0, does not own the images, points to Flickr's terms and forbids
  passing the images on.
- D-FINE's authors warn that their own Objects365-trained files "should not be assumed to be commercially cleared".
  Roboflow states that its Nano to Large detectors are commercially usable. The two readings conflict.
- RF-DETR Atto, Femto, Pico, XL and 2XL are under Roboflow's own licence, not Apache-2.0.

## Consequence

D-FINE-N has the fewest open questions of the models looked at: COCO for the detector, ImageNet for the backbone. The D-FINE files whose names contain `obj365` or
`obj2coco`, and every RF-DETR size, need a decision about Objects365 before they are offered.

## Sources

- https://huggingface.co/ustc-community/dfine-nano-coco
- https://github.com/Peterande/D-FINE (README, licence note; configs/dfine/dfine_hgnetv2_n_coco.yml)
- https://huggingface.co/Roboflow/rf-detr-nano and https://github.com/roboflow/rf-detr (README, License)
- https://arxiv.org/abs/2511.09554
- https://cocodataset.org/dataset/termsofuse.htm
- https://www.objects365.org/download.html
- https://github.com/PaddlePaddle/PaddleClas/blob/develop/docs/zh_CN/models/ImageNet1k/PP-HGNetV2.md
- https://huggingface.co/timm/hgnetv2_b0.ssld_stage1_in22k_in1k
- https://huggingface.co/datasets/ILSVRC/imagenet-1k (the ImageNet terms of access, repeated there)
