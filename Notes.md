Next steps for Morris Maze v0:
1. use the truncated bool in the environment to set maximum steps, and modify the training code to stop when truncated is false - **DONE**
2. be able to plot trajectory of an episode after agent has been trained 
3. plot actor-critic loss over episodes, running reward over episodes - **DONE**
4. The network does not seem to be learning how to solve the maze: ![alt text](image.png)
5. Try fixing the platform position in an env of size 50 (2500 pixels) and not randomizing it 
6. Do a parameter search for the best alpha and gamma

Morris Maze v1:
1. reward structure becomes 1 if target else -0.1*distance
2. Find ideal network structures: layers, hidden units - do a parameter search for each variation

Morris Maze v2:
1. reward structure becomes 1 if target else 0.1 if movement vector is aligned to platform

