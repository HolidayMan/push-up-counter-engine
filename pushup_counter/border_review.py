"""Blind frame review for group submissions filmed across a frame boundary."""

# Each event is read from the original frames. Neither local timestamps nor the
# other visual reviewer's verdict is included in the model's input.
BORDER_INSTRUCTIONS = """Use the group's counting convention for a partially framed set.
First identify the person doing the exercise. A recognizable person leaning in a press
position with head, shoulders or back travelling together against a stationary background
can establish the set even if palms, elbows and floor are outside the picture.
If a single extremum is outside, the same person moving down out of view and returning
up into view completes ONE repetition. Track from the previous visible upper position
through the descent, brief absence at the edge, and back to the next visible upper
position. Timestamp top_after at the high point of the returning head/shoulders
(or the start of its plateau). Count the first descent if the person starts in the
upper position. Count a final completed return before they stand up. Ignore the
act of getting into or out of position, adjusting hair, an initial lone appearance,
or a descent cut off by the end. Judge each cycle visually, including slow/held
and closely spaced ones. Do not guess missing cycles from the exercise rhythm.
A crop showing just an unidentified moving patch, a moving camera, a different
activity, or a gap that could contain entire extra cycles cannot establish the total:
return uncertain. If all excursions are individually visible, uncertainty about hand
spacing or full depth affects only the variant and does not invalidate this count."""

BOUNDARY_INSTRUCTIONS = BORDER_INSTRUCTIONS + """

Audit the boundaries at this denser sampling. Compare the height and size of the
head/shoulder contour in the FIRST and LAST frames with its heights at several
interior upper positions. A clipped first frame partway down, with only a sliver
of the person visible, cannot be a top_before. A clipped last frame partway up
cannot be a top_after merely because something is reappearing. In the middle,
write down the frame of each fully attained upper position in order. Count the
links between upper positions that bracket a descent: the initial upper pose is
the anchor. If the clip starts or ends at that pose, the endpoint can be used.
In the explanation explicitly describe both boundaries and which upper positions
can serve as endpoints. Do not infer motion outside the recorded interval."""
