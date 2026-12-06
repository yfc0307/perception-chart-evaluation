# Third-party sources

The MIT license covers original project code and documentation. External software, model weights, recordings and beatmaps retain their own licenses and terms. This repository does not bundle those assets or third-party source trees.

- [osu! beatmaps](https://osu.ppy.sh/beatmapsets): ranked Beatmap IDs identify the study corpus. Obtain charts and music separately.
- [MERT-v1-95M](https://huggingface.co/m-a-p/MERT-v1-95M): frozen acoustic features.
- [MuScriptor](https://github.com/muscriptor/muscriptor) and [medium weights](https://huggingface.co/MuScriptor/muscriptor-medium): automatic music transcription. The adapter pins its source and weight revisions.
- [MuGDiffusion](https://github.com/Keytoyze/Mug-Diffusion): evaluated generator, source revision `c2903d4e3d7216d94ef512a9872bc77423c6e0ac`.
- [Mapperatorinator](https://github.com/OliBomby/Mapperatorinator): evaluated generator, source revision `d31a634710945d74eb8efb72d54c0ea85a6d60c2`.

NumPy, PyTorch, Transformers, Hugging Face Hub, Safetensors, PyYAML, Matplotlib and Pillow are installed as dependencies. FFmpeg is an external executable used for audio decoding.

Generator comparisons use previously selected outputs, reference timing, difficulty targeting and logged postprocessing. The repository records their evaluation scores. It does not redistribute the generated chart files or reproduce their generation by running the evaluation command.
