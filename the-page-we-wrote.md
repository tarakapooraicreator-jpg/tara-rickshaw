# Brief: "Mumbai auto rickshaw at dusk"

Build one 10 second 3D shot in Blender from code. No downloaded models, textures or images: everything is made in Python.

**The shot.** A black and yellow Mumbai auto rickshaw drives along a street at dusk, just after rain. One unbroken take. The camera travels with it and drifts slowly from a front three-quarter view to a side view.

**The auto.** It must be recognisable at once as a real Mumbai auto rickshaw: one front wheel, two back wheels, open sides, black lower body, yellow front and yellow canvas roof, a windscreen with a wiper, two round headlights that are on, side mirrors, a red passenger seat. About 2.6 m long, 1.3 m wide, 1.7 m high. A driver in a khaki shirt sits inside with his hands on the handlebar. The wheels turn at the right speed for the distance covered.

**The street.** A row of three-storey buildings with balconies and lit windows, small shops at street level with lit sign boards in English (for example TARA TAILORS, VADA PAV, BOOK DEPOT, CHAI & SNACKS), street lamps, trees, overhead cables, a pavement with a black and yellow kerb, a few people standing on the pavement. Wet asphalt with reflections of the signs.

**The light.** Purple and orange evening sky, warm shop light, headlights on the road.

**What counts.** Someone from Mumbai should believe the auto at first glance. Good proportions, nothing floating, nothing cutting through anything else, readable signs, a well framed picture, smooth movement.

**Format.** 1280 x 720, 24 frames a second, 240 frames, one shot, no sound, no text over the picture. Rendered with Cycles.

**Deliver** in the work folder: `scene.py`, which builds the whole scene, sets frames 1 to 240 and the output path `build/f####.png`, and ends without rendering. The final film is rendered afterwards with the same settings for everyone, from your last `scene.py`.
