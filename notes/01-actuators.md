# 01 actuators

Paper: Proprioceptive Actuator Design in the MIT Cheetah (Wensing et al.), see refs/links.md for my sourcings

## //Q&A I gave myself based on research.

**Q:** To make a motor stronger without much gearing, do you make it longer or wider? Why?                                              
**A:** Wide. Straight pancakes on the frame. As that would obviously mean there is more torque to deliver meaning better response and acceleration, kind of a catch tho I see it with a turbocharger effect as a wider motor means more mass to lugg. But hey that pays off with inertia I guess... Plus that would mean the sensitivity for proprioceptive force would be more accurate because less gearing needed.

**Q:** When the foot slams the ground at 10 km/h the force spike of energy has to go somewhere. A spring or no spring and let the backdrivable motor give? What's the price of each thingy?  
**A:** Well shit Biomimicry pays off here. You store the leftover energy as potential energy in the spring. By the next move it pushes with. Ofc there is a small trim of energy keeping it in place but when youre that fast its instantaneous and gives good reward. And the price to pay is either option *A:* you gain effiency but proprioceptive response (the spike of energy that pushes against motor you use as a way to sense) may get finicky. Or *B:* raw response but you'd burn more energy getting it back in motion.

**Q:** So for Mac: pure A, pure B, or B + soft feet?                                                                                                  
**A:** B with soft feet. and ofc with software-controlled "virtual springs" sure it may burn energy but hm. a sad price to pay


## //Locked in for Mac rn
- Wide pancake motors, as wide as fits in the hip
- Low gear ratio, roughly 6:1 single stage planetary
- No springs in the joints, backdrivable, virtual springs in software
- Soft ball feet as the mini spring

