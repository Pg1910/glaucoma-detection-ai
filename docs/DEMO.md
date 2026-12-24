# Showing GlaucFusion

About five minutes. Start `start.bat` ten minutes early. It needs about 25 seconds, then opens the
browser. Each photograph after that takes about half a second on the GPU, or 2.5 seconds without one.

1. **Examine.** Choose one of the unseen patients. While it loads: "This photograph comes from
   a collection the model never trained on, and I do not know what it will say."
2. **The answer.** Read the decision aloud, then press *Reveal the diagnosis*. The twelve demo
   patients were drawn at random before the final model was trained. It gets eleven right and
   is not certain about one, patient 8, who has glaucoma. That is better than its average, so
   say so, and show patient 8: declining to answer is a feature. Patient 1 shows the
   attention view best.
3. **The optic nerve.** Teal is the disc, yellow the cup. The bars around it are the rim,
   and orange marks where it is thinnest. Glaucoma thins the rim.
4. **Model attention.** Switch the view to show which patches raised the score.
5. **Where was this photograph taken?** Move the slider from a glaucoma clinic to a screening
   camp. The same score means something different when the disease is rare.
6. **Evidence.** Results by collection, with intervals, next to the first version of the project.
7. **A bad photograph.** Upload a blurred or non-retinal picture. It is refused with a reason,
   and gets no score.

## Questions to expect

**How is this different from the first version?**
The first version scored no better than chance on its own test set. `docs/AUDIT.md` lists why:
wrong labels, the same patients in training and test, and different preprocessing in training
and use. Those were fixed before any model was trained.

PAPILA is the only collection new to both versions, so it is the fair comparison. There the best
first-version model scores AUC 0.39 as written and 0.80 with its input errors repaired. This one
scores 0.90.

**How do you know it did not memorise the test images?**
Every pair of images was compared by its vessel pattern to find copies, patients never cross a
split, and the headline numbers come from collections that were not used at all.

**Could it be recognising the camera instead of the disease?**
That is how many published models fail. Each training source supplies healthy and glaucoma eyes
at the same rate, so the camera says nothing about the answer. Results are reported per
collection, never pooled, because pooling would hide this.

**Where is the fusion?**
The disc and cup maps enter the optic-nerve network as extra input, the measured ratios enter as
a third branch. The final score is exactly the weighted average of the three readings, with
weights chosen for each eye. The Evidence page shows each part on its own.

**Is a cup-to-disc ratio not enough?**
The Evidence page compares against it on the same photographs.

**How well does it do, in one sentence?**
On four collections it never trained on, it ranks a glaucoma eye above a healthy one 86% to 94%
of the time (AUC 0.86 to 0.94, average 0.905).

**What is its biggest weakness?**
Sensitivity at a new hospital. The threshold is set to find 90% of glaucoma, and does so on
internal test data, but finds only 70% to 84% in the held-out collections. A clinic would have
to set the threshold on its own patients first. Say this before they ask.

**Does combining three readings really help?**
Not measurably at a new hospital. A network trained on the optic nerve alone averages 0.911 on
the held-out collections, against 0.905 for the full model, and the difference is within the
margin of error (the full model's lead is -0.021 to +0.007). On the internal test the full model
is ahead, 0.936 against 0.919. What is clear is its lead over the cup-to-disc ratio alone (0.848)
and over the repaired first version (0.79 to 0.81). Say this before they ask.

**Then why keep the full model?**
It was the chosen design before the simpler ones were trained, and switching because of the
held-out scores would turn the test data into training data. It also reads the whole retina when
the optic nerve cannot be found. The honest next step is to compare the two on a new collection.

**Do the disc and cup maps help the network?**
Not clearly. Without them the held-out average is 0.898 against 0.905, within the margin of
error, and the internal test is slightly better (0.942 against 0.936). Their certain use is the
measurements shown to the clinician.

**Is the result luck?**
The model was trained again from a different random start. The average over the four collections
was 0.904, against 0.905.

**Did you look at the test data while building it?**
The model, its calibration and its threshold were fitted without it. One rule, how sources are
weighted when setting the threshold, was revised after a first look at the held-out results,
using internal data only. The AUC values do not depend on it. The model card explains this.

**Can it be used on patients?**
No. It has not been tested in a prospective study or approved. `docs/MODEL_CARD.md` lists its limits.
