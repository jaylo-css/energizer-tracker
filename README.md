# Energizer Participation Tracker

**Website (no install):** https://jaylo-css.github.io/energizer-tracker/ (open in Chrome or Edge, allow the camera).
**Game mode (website):** choose the brain-break video file once, click *Start the game*. The game plays full screen on the TV with the camera in the top-right corner. After each level (detected from the dark "Level N" cards between levels) it pauses, shows the top movers and who needs more energy, then continues. At the end it shows the overall winners. Keys: Space pause, L end level now, N skip results, Q final winners, F full screen, Esc setup.
**Windows app:** [EnergizerTracker-Windows.zip](https://github.com/jaylo-css/energizer-tracker/releases/latest/download/EnergizerTracker-Windows.zip)

A webcam watches the room while the brain-break video plays on the projector.
The program finds every person, follows each one, and scores how much they are
really moving (running in place, jumping, squatting). When you finish, it shows
the **top participants** with a photo of each one.

## 1. Setup (once, about 5 minutes)

You need Python 3.9 to 3.12 (python.org). Then open a terminal
(Windows: *Command Prompt*, Mac: *Terminal*) in this folder and run:

```
pip install -r requirements.txt
```

The pose model `yolo11n-pose.pt` is already in this folder, so no internet is needed on the day.

## 2. Run it in the seminar

1. Put the laptop/webcam at the front, facing the students, high enough to see every row
   (on top of a cabinet or a tripod works well). Make sure the whole room is in frame.
2. Start the program:
   ```
   python energizer_tracker.py
   ```
   (Use `--source 1` if it opens the wrong camera, e.g. the built-in one instead of a USB webcam.)
3. Start the energizer video on the projector. Press **R** right when the game starts to reset the scores.
4. When the video ends, press **Q**. The leaderboard appears. Put it on the projector and announce the winners.
   Press **W** to switch to a view of the room with the winners' spots numbered 1–5, so you can point at them.

Keys: **Q** finish · **SPACE** pause · **R** reset scores · **H** hide the live top list · **W** (on the leaderboard) room view

Handy options:

| Option | What it does |
|---|---|
| `--top 3` | Announce 3 winners instead of 5 |
| `--duration 240` | Stop automatically after 240 seconds |
| `--start-delay 10` | Start scoring 10 s after launch |
| `--imgsz 960` | Better for a big room where people at the back look small (slower) |
| `--model yolo11s-pose.pt` | More accurate model (slower, downloads once) |
| `--save session.mp4` | Record the annotated video |
| `--source myclip.mp4` | Run on a recorded video instead of the webcam |

Results are saved in the `results/` folder: `leaderboard.png`, `winners_in_room.png`, `results.csv` (everyone's score).

## How the score works

- **Movement points**: how far each person's body keypoints (head, shoulders, arms…) move per second,
  measured relative to their own body size, so people at the back aren't disadvantaged. Small jitter counts as zero.
- **Jump/squat bonus**: +3 points each time the head and shoulders make a big down-and-up movement.
- **Active %**: the share of the time the person was visibly moving.

In a classroom people stay in their spot, so if the camera briefly loses someone (someone walks in front),
they keep their number and score when they reappear in the same place.

## Tips for good results

- Light the room (don't turn the lights off for the projector if you can avoid it).
- People fully hidden behind monitors or other people can't be scored; tell the back rows to stand up straight.
- Speed barely depends on how many people are in the room. In testing it ran at about 35 frames per second
  on a 4-core CPU with the default settings; a typical laptop should manage 10 or more, which is plenty.
  If it's slow, close other apps and keep the default `--imgsz 640`.
- Do a 30-second test the day before with a few people.

## Demo

`demo/demo_output.mp4` shows the program on a test video (`demo/test_input_classroom_sim.mp4`) made from photos of
10 real people animated with different effort levels: jumping, squatting, a mix, running in place, active only at
the start, and standing still. The ranking came out in exactly that order of effort.
