# Which model, and what its licence allows

Checked 2026-12-29. This is a reading of the published terms, not legal advice.

## Chosen for the measurement: D-FINE-N (COCO)

- Weight file: `model.safetensors` in `ustc-community/dfine-nano-coco` on Hugging Face, revision
  `066438d3d8f0da137a37b38fdf3368fd4afceced`, 15 MB. The model card says Apache-2.0 and names COCO as the
  training data. The file format holds only numbers, no code.
- Code: `Peterande/D-FINE`, Apache-2.0. Published accuracy 42.8 mAP on COCO val2017.
- Detector training data: COCO train2017. COCO's terms put the annotations under CC BY 4.0 and say the consortium
  does not own the images; use of the images must follow Flickr's terms.
- The backbone starts from PP-HGNetV2-B0 weights (the URL is in the project's backbone file). What those were
  trained on, and on what terms, is **not verified**.

## Not chosen: RF-DETR Nano

- `Roboflow/rf-detr-nano`: Apache-2.0 on the card and in the project README; 48.4 mAP at 384x384; 122 MB.
- The model card names only COCO. The paper (arXiv 2511.09554) describes pretraining on Objects365 as well.
- Objects365 puts its annotations under CC BY 4.0, does not own the images, points to Flickr's terms and forbids
  passing the images on.
- D-FINE's authors warn that their own Objects365-trained files "should not be assumed to be commercially cleared".
  Roboflow states that its Nano to Large detectors are commercially usable. The two readings conflict.
- RF-DETR Atto, Femto, Pico, XL and 2XL are under Roboflow's own licence, not Apache-2.0.

## Consequence

D-FINE-N trained on COCO alone has the fewest open questions. The D-FINE files whose names contain `obj365` or
`obj2coco`, and every RF-DETR size, need a decision about Objects365 before they are offered.

## Sources

- https://huggingface.co/ustc-community/dfine-nano-coco
- https://github.com/Peterande/D-FINE (README, licence note; configs/dfine/dfine_hgnetv2_n_coco.yml)
- https://huggingface.co/Roboflow/rf-detr-nano and https://github.com/roboflow/rf-detr (README, License)
- https://arxiv.org/abs/2511.09554
- https://cocodataset.org/dataset/termsofuse.htm
- https://www.objects365.org/download.html
