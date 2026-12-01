# 02 mini cheetah

Paper: Mini Cheetah: A Platform for Pushing the Limits of Dynamic Quadruped Control (Katz et al.), see refs/links.md for my sourcings

## //Q&A I gave myself based on research.

**Q:** Why one identical actuator for all 12 joints instead of just a custom one per joint? What do you gain and what do you give up?  
**A:** you lose complexity and gain predictability along side that if a motor dies you don’t have to go through a process, get the same motor and jam the cunt in there. But what you give up is full potential. The hip likely would like fatter motors for more torque for more aggressive movement. But planetary gears cover that. well partly. more gearing means reflected inertia goes up with ratio squared and the motor gets numb to force, so you lose the proprioception the whole design is built on. which hm fuck thats why MIT only gives the knee a small extra reduction and not a fat one. and on top of that you buy 12+ of the same part so bulk price, one spare fits every joint besides one driver one firmware tuned once. modularity maxxing.

**Q:** Off the shelf hacked drone motors vs custom-designed ones. What's the catch with each of em and which fits Mac?  
**A:** Hacked drone motors course, homie of mine already said do that. The price to performance and usability in my case would benefit far more with hacked drone motors. BUT there is a catch tho. Drone motors get cooled by their own prop blasting air over the coils and in a leg its slow, has heavy load AND zero airflow, the exact recipe for cooking it to shreds. plus quality varies batch to batch but hey my chinese agent is cool I HOPE, anyway models get discontinued so ill likely have to stock spares, and I gotta add my own encoder cus a drone motor doesnt care where its pointing. custom dodges all that but pricey and slow. still drone motors for v1.

**Q:** Why give every motor its own driver and network them instead of one big board in the body running all 12 motors through long wires?  
**A:** Pshhh so putting a dedicated driver on each motor and networking them over a fast bus (like CAN-FD or EtherCAT from my google search) is FAR superior to a central driver board because it shrinks high-current high-noise power paths to millimeters and replaces a massive wiring harness nightmare with a lightweight fault-isolated network. Besides in a 25 kg quadruped like Mac, a centralized driver board running 12 motors is essentially asking for electromagnetic chaos, mechanical wire fatigue and single-point failures that will bleed over. NOT TO FORGET when centralized every brushless motor needs 3 thick phase wires plus pshhhh 3–5 encoder/Hall sensor wires. Running 7–8 wires × 12 motors through moving hip joints creates an 84+ wire nightmare that stiffens the joints and snaps to crumbling dust from metal fatigue after a few thousand trot cycles, so long term no bueno, which is why distributed design would be far better. You only need to route four wires to each leg such as two thick DC power wires (V+ and GND) and a thin twisted pair for data. Besides depending on the board you COULD (not so sure) daisy-chain the three motors on a single leg together, which would save weight and ofc wear.
Update: Yep confirmed CAN is literally a bus so daisy chaining 3 motors per leg is exactly how its done, power can chain the same way. MIT used plain CAN not EtherCAT, split over multiple buses cus 12 motors communicating 1000x a second each clogs one bus. So one bus per leg it is.

**Q:** Why is it OK to pretend the legs weigh nothing? Which decision you already locked in makes that cheat legit?  
**A:** likely because mounting all the heavy motors up at the hip makes the "massless leg" cheat legit practice. because if you consider the physics putting the motors in the torso concentrates roughly 85–90% of Mac's 25 kg in his main body, leaving only ultra-light carbon/aluminum sticks  for his legs (psh like 400 g fuck do i know?) swinging around through the air.
Update: The guess was a ballpark, legs are like 10% of total mass on the Mini Cheetah so for Mac thats 2.5 kg spread over 4 legs, roughly 600 g each. And the hip/knee motors technically ride on the thigh but right at the pivot, and swing inertia goes with distance squared so mass at the pivot barely counts. the cheat only covers the legs on the ground tho, swinging legs get their own simple foot path control.


## //Locked in for Mac rn
- One identical actuator for all 12 joints, knee gets a bit of extra gearing
- Hacked off the shelf drone pancake motors, gearbox stuffed inside the motor
- Own driver board on every motor, CAN bus with one bus per leg daisy-chained. 4 wires per leg !!
- Legs roughly 10% of total mass so the "brick with massless legs" controller works in this case
