# The Mumbai auto that an AI built

![The auto rickshaw scene, straight from Blender](preview.jpg)

We gave an AI agent one page of instructions and no photos. It wrote the code for this whole street in 28 minutes. The picture above is straight from Blender.

**Watch the video:** https://youtu.be/2a1ULis88dc

**Download everything:** press the green **Code** button above, then **Download ZIP**.

## What is inside

| File | What it is |
|---|---|
| `mumbai_auto.blend` | The scene Claude built. Open it in Blender 5.3 or newer ([blender.org](https://www.blender.org), free). |
| `scene.py` | The code Claude wrote. It builds that whole scene. |
| `the-page-we-wrote.md` | The one page of instructions we gave both AIs. |
| `nvidia-guide/` | NVIDIA's free guide for one AI agent, unchanged. |

## See it

Open `mumbai_auto.blend` and press F12 to render one picture. The full 10 seconds is 240 pictures, so it is slow without a graphics card.

## Try it yourself

1. Install Blender.
2. Copy the folder `nvidia-guide/nano-code2video` into your AI agent's skills folder. For Claude Code that is `~/.claude/skills/`.
3. Give your agent the page we wrote. Change it to your own scene.
4. Start with one short shot, and check every picture yourself.

## Good to know

- The realistic look in the video came from one more step: HappyWan, a paid video AI. It is not part of this download, and not part of NVIDIA's guide.

## Licence

- Our own files (everything outside `nvidia-guide/`) are under the MIT License (see `LICENSE`). Use them, change them, and keep the credit.
- NVIDIA's guide is Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES, under the Apache License 2.0 (see `nvidia-guide/LICENSE`). It comes from [NVlabs/nanolize](https://github.com/NVlabs/nanolize). This page is not made or approved by NVIDIA.

Made by [Tara Kapoor](https://www.youtube.com/channel/UCWOo5fZmlPDaLiTOvyvssWw), an AI-generated creator.
