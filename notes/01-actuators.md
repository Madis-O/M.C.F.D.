# 01 actuators

Paper: Proprioceptive Actuator Design in the MIT Cheetah (Wensing et al.), see refs/links.md for my sourcings

## //Q&A I gave myself based on research.

**Q:** To make a motor stronger without much gearing, do you make it longer or wider? Why?                                              
**A:** Wide. Straight pancakes on the frame. As that would obviously mean there is more torque to deliver meaning better response and acceleration, kind of a catch tho I see it with a turbocharger effect as a wider motor means more mass to lugg. But hey that pays off with inertia I guess... Plus that would mean the sensitivity for proprioceptive force would be more accurate because less gearing needed.

**Q:** When the foot slams the ground at 10 km/h the force spike of energy has to go somewhere. A spring or no spring and let the backdrivable motor give? What's the price of each thingy?  
**A:** Well shit Biomimicry pays off here. You store the leftover energy as potential energy in the spring. By the next move it pushes with. Ofc there is a small trim of energy keeping it in place but when youre that fast its instantaneous and gives good reward. And the price to pay is either option *A:* you gain effiency but proprioceptive response (the spike of energy that pushes against motor you use as a way to sense) may get finicky. Or *B:* raw response but you'd burn more energy getting it back in motion.

**Q:** So for Mac: pure A, pure B, or B + soft feet?                                                                                                  
**A:** B with soft feet. and ofc with software-controlled "virtual springs" sure it may burn energy but hm. a sad price to pay

**Q:** Mac stomping mid-trot vs Mac standing still holding his ~25 kg. Which is harder on the motor and why? What does that say about motor size?  
**A:** Mid trot because on all fours 25KG = 245N is shared on all 4 legs. Meaning each leg experiences 61N, but mid trot that doubles because only 2 legs are active per trotting action. meaning 245N of force is put onto 2 legs. meaning 122N per leg. And not to forget decelerating and reversing momentum, as the motors aren't ONLY holding the weight but also absorption of the downward kinetic force and then suddenly bringing it back up. Which means the Ground Reaction Forces could be psh 2-3x the bodies total weight (like 500-750N) split across 2 leg stances. And what it tells me for how big the motor needs to be. Fuck. It's like 2 separate issues in itself. At standstill the motors hold up the body and even if load is balanced the load is still on meaning continuous heat losses with constant current holding the position would slow boil the motors up. And for mid trot hmmmmmm, definitely the current spikes and back-EMF (learned this the hard way with Project Odradek. Solenoids for ya.) as much energy is required to absorb shock and return the cunt in motion, causing massive current spikes and back EMF in response of shock. Fuck now I need to consider wattage voltage and amperage. kankerzooi.

**Q:** Knee motor at the knee, or up at the hip with a rod or belt down the thigh? Why??  
**A:** Hip always, sourced it from Mini cheetah and ofc I've come to lean on the 3 actuators per leg all located tightly bunched up at the hips. one on the body. 2 basically twins on the upper frame connected to the body connected actuator. and for the reasoning this is just gut and tbh eh im lazy. but fine reasoning for ya unsprung mass. Same shit as a car, heavy wheels and brakes make the suspension slow and crashy. Motor hanging at the knee = heavy end of the leg = slower swing, more energy burned every stride and harder slams on the ground. keep all the mass at the hip and the leg stays a light stick that whips fast meaning lugging less weight for excelleration.


## //Locked in for Mac rn
- Wide pancake motors, as wide as fits in the hip
- Low gear ratio, roughly 6:1 single stage planetary
- No springs in the joints, backdrivable, virtual springs in software
- Soft ball feet as the mini spring
- All 3 motors per leg bunched at the hip, knee driven down the thigh-ish
- Motor sized for trot peaks, heat checked against standing still
