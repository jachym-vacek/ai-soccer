# Sector Rays, so the Ball is never lost between Rays

With 32 thin line Rays, neighbouring Rays are 11.25° apart, so the 0.5 m Ball slips between them beyond about 2.5 m. A trained Policy saw the Ball in only about half its Decision Steps against Random. We let each Ray cover its whole wedge (360° / Ray count) instead: the Ray reports the nearest thing of each kind whose width overlaps the wedge. A thing is hidden under Occlusion only if nearer things cover all of its width inside that wedge. Walls are still measured along the wedge's centre line, and a Goal mouth counts whenever any part of it lies in the wedge. Rays stay evenly spaced and facing-free, and the Observation keeps the same length. The behaviour is the sensor setting `ray_shape = "sector"`, while the preset default stays `"line"`, so the frozen configs of older runs keep giving their Checkpoints the Observations they were trained on.

## Considered Options

- **Bigger Ball**: being seen at 12 m with 32 Rays needs a Ball about 2.4 m wide, half the Goal mouth. That changes the game, not just perception.
- **Denser Rays "in front"**: Players have no facing direction. Densifying toward the opponent Goal makes the 270° behind worse, which is where the Ball is when defending. Densifying along velocity makes Ray directions change every Decision Step and leaves a standing Player with no front.
- **More uniform Rays**: 64 Rays see the Ball 84% of the time and 128 see it 95%, at 2–4× the Observation length and less throughput. This is the fallback if sector Rays disappoint.
- **Sub-rays per wedge**: these keep line Occlusion, but 4 sub-rays only extend reliable Ball range to about 10 m.

## Consequences

A Ray is now a narrow wedge, not a line, under `ray_shape = "sector"`, and the Viewer's Ray overlay should show it that way. Policies trained with one Ray shape can't play under the other.
