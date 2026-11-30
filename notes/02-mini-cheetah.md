# 02 mini cheetah

Paper: Mini Cheetah: A Platform for Pushing the Limits of Dynamic Quadruped Control (Katz et al.), see refs/links.md for my sourcings

## //Q&A I gave myself based on research.

**Q:** Why one identical actuator for all 12 joints instead of just a custom one per joint? What do you gain and what do you give up?  
**A:** you lose complexity and gain predictability along side that if a motor dies you don’t have to go through a process, get the same motor and jam the cunt in there. But what you give up is full potential. The hip likely would like fatter motors for more torque for more aggressive movement. But planetary gears cover that. well partly. more gearing means reflected inertia goes up with ratio squared and the motor gets numb to force, so you lose the proprioception the whole design is built on. which hm fuck thats why MIT only gives the knee a small extra reduction and not a fat one. and on top of that you buy 12+ of the same part so bulk price, one spare fits every joint besides one driver one firmware tuned once. modularity maxxing.

**Q:** Off the shelf hacked drone motors vs custom-designed ones. What's the catch with each of em and which fits Mac?  
**A:** Hacked drone motors course, homie of mine already said do that. The price to performance and usability in my case would benefit far more with hacked drone motors. BUT there is a catch tho. Drone motors get cooled by their own prop blasting air over the coils and in a leg its slow, has heavy load AND zero airflow, the exact recipe for cooking it to shreds. plus quality varies batch to batch but hey my chinese agent is cool I HOPE, anyway models get discontinued so ill likely have to stock spares, and I gotta add my own encoder cus a drone motor doesnt care where its pointing. custom dodges all that but pricey and slow. still drone motors for v1.


## //Locked in for Mac rn
- One identical actuator for all 12 joints, knee gets a bit of extra gearing
- Hacked off the shelf drone pancake motors, gearbox stuffed inside the motor
