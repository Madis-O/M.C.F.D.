# 04 sizing

Phase 3 of MCFD, turning //Locked in into the fancy numbers. See specs/mac-v1.md for the sheet. All numbers are approx.

## //Q&A I gave myself based on research.

**Q:** How tall should Mac be at the hip, and how long should the legs be?  
**A:** Not quite sure. I want to be mathematically in the sweet spot. So Froude (googled it) number, v^2 / (g x hip height), trot band is roughlyy pshh 0.5 to 2.5. 10 km/h at 0.45 m hip height lands at 1.75, solid trot with 0.25 m thigh and shin. Smaller is begging to gallop, bigger costs way more torque and leg weight. 

**Q:** Build the motors for the deepest crouch (option A) or the normal working range and let software block deeper (option B)?  
**A:** Hm. From pure gut feeling considering all of our motors are the same. B. As there is less weight acting as extra load. And not to mention we have 2 motors dedicated to each leg with a third as support with more sophisticated movement. Torque is force x lever arm, straight leg the lever is basically zero, deep crouch it's like 90 Nm vs 40 in a normal stance, so no thanks. Hip and knee do the heavy lifting forward and back, third one just swings the leg sideways for more sophisticated movement and turning.

**Q:** 12:1 gearing instead of 6:1, what does Mac gain and lose with the change of ratios?  
**A:** He gains torque but speed is shit. Also not to mention due to a higher ratio like 12:1 the force feedback would be more numbed down. Meaning our blind sensing wouldn't work out so well. Reflected inertia goes up with the ratio squared so 12:1 feels 4x heavier to the motor. Speed isn't even the problem to begin with, 6:1 only spins the motor around 570 rpm (google estimate again)

**Q:** ~8 Nm at the motor, small motor with lots of current or bigger wider motor with less current?  
**A:** Hacked drone motors, shits cheaper and probably works just as well. Plus bigger wider motor, less current means we can relax on the battery, plus less heat, cus 80 Amp on constant load is BOUND for melting connectors down the road. Low KV is what a leg wants anyway, and it still needs cooling since a drone motor expects a prop blowing air over it.

**Q:** 24V or 48V?  
**A:** I'd go with 48V, means higher voltage and less amp running, so less heat BUT theres a catch, back-EMF, my Odradek lesson. Spikes ride on top of the supply so parts need way more margin, pricier and nastier if something shorts. 24V for now and 48 down the road if proven to work.

**Q:** How long should Mac run on one charge?  
**A:** 30 min baseline, 1 hour preferable. I'd like to have decent runs with it. Depends on the size and availability of the batteries, so no single huge pack. One ~13 Ah 6S pack is the 30 min, battery compartment holds 2, but we only run with 1 until 2 seems good down the road.


## //Locked in for Mac rn
- ~25 kg, ~0.45 m hip height, 0.25 m thigh and shin, all approx
- Motors for the normal range (~40-50 Nm), software blocks deep crouches to save powrr
- 6:1 stays, higher ratio numbs the blind sensing
- Bigger, wider, low-KV hacked drone motors
- 24V now, 48V later
- Battery bay holds 2 packs, run with 1 (~13 Ah 6S, ~30 min)
