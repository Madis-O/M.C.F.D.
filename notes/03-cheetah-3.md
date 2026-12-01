# 03 cheetah 3

Paper: MIT Cheetah 3: Design and Control of a Robust, Dynamic Quadruped Robot (Bledt et al.), see refs/links.md for my sourcings

## //Q&A I gave myself based on research.

**Q:** With no eyes,how does Mac know his foot hit something too early OR found nothing where the ground should be?  
**A:** Mac feels the ground directly through his motors's electrical current, using proprioceptive sensing. Like I already mentioned in Paper 01 And how it usually goes is that Mac walks as usual. legs swing as usual. legs have prediction that a full proper trot is made but when the leg ends up crashing short and the pushback causes strain on the motor, meaning spike in current. which causes the sensing. but without response whats the fucking point of sensing. so you make the leg have a step over reflex and let the leg lift its knees a bit. 
Update: Two cases tho. 1: hit something early: if its basically ground just plant the foot early and treat it as a step, if it snags mid swing then lift and reswing higher.  
2: found nothing: leg expected current to spike but it doesnt, so keep reaching down to find ground and shift weight onto the other legs meanwhile. Cheetah 3 doesnt trust just the current btw, it mixes timing in the gait + foot height + force to guess "am I touching ground yes/no".

**Q:** Metronome (fixed clock) or event-based (switch when the leg actually feels ground)? What goes wrong with the other one once the ground isnt perfectly flat?  
**A:** Event based. Going off of Boston Dynamics philosophy here where shits never pre scripted but it reacts. But the metronome still serves a half purpose. More so as a pacer. also as a prediction helper so it can somewhat tell "oh the foot spiked too early means somethings here" or "oh the foot spiked too late or not at all likely means there is a fall here" and fuck now I remember what breaks with pure metronome is that the foot lands early but the clock still says swing so the leg keeps shoving forward into the step means a trip. foot lands late but the clock says stance so the leg pushes on thin air so the body drops. thats why the clock is only the pacer so contact is the final say

**Q:** How would you estimate Energy use regardless of size, ranging from Mac all the way up to a Horse?  
**A:** Very rough on this but it's called Cost of Transport. energy / (weight x distance). no units so you can compare anything, lower = better regardless. Cheetah 3 trots at 0.45 means every meter forward costs the same energy as lifting itself 0.45 m straight up. why I care is because of the battery. Mac 25 kg at 10 km/h with CoT 0.45 = 0.45 x 245 N x 2.78 m/s = 300 W JUST to move, so battery size and runtime come straight out of this number. Fuckle


## //Locked in for Mac rn
- Blind, feels the ground through motor current
- Early contact = plant or step over, no contact = keep reaching + shift weight
- Event based gait, clock as pacer + prediction, contact gets the final say in action
