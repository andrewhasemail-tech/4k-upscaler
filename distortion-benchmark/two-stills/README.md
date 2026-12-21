# Where the two house stills disagree

The two-stills house uses the main Midjourney still plus a close-up of the red box
window (`window-closeup/best/window_closeup_4k_v2.png`), pinned onto the main still
with one homography (`register.py`, copied from the house thread) and draped on the
main still's depth. The close-up covers 1045 x 625 px of the 3264 x 5824 still.

| Map | Result | Check |
|---|---|---|
| Placement: where each still draws things (`placement.py`) | Median 0.2 px apart, 90% under 0.5 px, 1% over 2 px (main-still px) | Test shifts of 3 px and 2 px come back as 2.99 and 2.00 |
| Depth: each still read separately with Depth Pro (`depth2.py`, `shape.py`) | Median 5.3% apart, 90% under 17.5% (about 0.6 m on a 12 m wall); the close-up reads 3x more relief | A 5% test dent comes back as 4.3%, 0.4% elsewhere |
| Depth disagreement in pixels, end of orbit | Median 12 px apart at 4K, 80% of points over 5 px | |
| Depth disagreement in pixels, end of push-in | Median 67 px apart at 4K | |

The close-up's depth scale is matched to the main still's with one number (both read
the wall at about 12 m). The most forgiving match (scale and offset in inverse depth)
gives 1.6% and 3.6 px at the end of the orbit, but it also hides an added 5% dent
(only 0.7% comes back), so it is not used for the map.

Run: `HF_HUB_DISABLE_XET=1 python3 depth2.py; python3 placement.py; python3 shape.py; python3 compose_maps.py`
(needs torch, transformers, torchvision; Depth Pro runs on the CPU in about 75 s per still).
