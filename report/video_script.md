# Narration for the 2-minute video

- **0:00 SIFT vs. CNN: which photo matcher, when?.** Given one phone photo, which landmark or object is it? We compare classical matching with CNN descriptors.
- **0:10 The problem.** The answer is one specific place, not a category, and the query never looks exactly like the references.
- **0:20 Three pipelines.** SIFT counts geometrically consistent keypoint matches. The network gives one vector per image. The hybrid does both.
- **0:35 Two fixes that mattered.** Two fixes made the classical pipeline both much more accurate and much faster.
- **0:45 Real landmarks: the network wins.** On real landmarks seen from very different positions, the CNN clearly beats SIFT. Everything beats the baselines.
- **1:00 Flat objects, controlled conditions: SIFT wins.** Changing one condition at a time, SIFT is far more robust, except in near darkness, where the CNN degrades later.
- **1:18 Cost as the database grows.** The network's query time stays flat while classical matching grows linearly. SIFT, however, loses less accuracy to distractors.
- **1:30 Saying "unknown".** Rejecting unknown places is hard. The hybrid does best.
- **1:38 Success and failure.** The two methods succeed on different photos, which is the case for combining them.
- **1:48 Take-away.** Retrieve with a network, verify with geometry. No single method wins everywhere. Thank you.
