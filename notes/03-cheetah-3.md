# 03 cheetah 3

Paper: MIT Cheetah 3: Design and Control of a Robust, Dynamic Quadruped Robot (Bledt et al.), see refs/links.md for my sourcings

## //Q&A I gave myself based on research.

**Q:** With no eyes,how does Mac know his foot hit something too early OR found nothing where the ground should be?  
**A:** Mac feels the ground directly through his motors's electrical current, using proprioceptive sensing. Like I already mentioned in Paper 01 And how it usually goes is that Mac walks as usual. legs swing as usual. legs have prediction that a full proper trot is made but when the leg ends up crashing short and the pushback causes strain on the motor, meaning spike in current. which causes the sensing. but without response whats the fucking point of sensing. so you make the leg have a step over reflex and let the leg lift its knees a bit. 
Update: Two cases tho. 1: hit something early: if its basically ground just plant the foot early and treat it as a step, if it snags mid swing then lift and reswing higher.  
2: found nothing: leg expected current to spike but it doesnt, so keep reaching down to find ground and shift weight onto the other legs meanwhile. Cheetah 3 doesnt trust just the current btw, it mixes timing in the gait + foot height + force to guess "am I touching ground yes/no".


## //Locked in for Mac rn
- Blind, feels the ground through motor current
- Early contact = plant or step over, no contact = keep reaching + shift weight
