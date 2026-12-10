## Custom robotic arm for research purposes

Robotic arm files and training policies for it. <br />
Sees URDF file and STL shapes in the `v1_robot` folder <br />


####
To train RL check `train.py` <br />
To train imitation learning use `train_il.py` <br />

####
Trained pick-and-place demo (generate more with `python control.py --save_path gifs --num_records 6 --policy runs/pick_bc.pt`):

![Pick and place demo](assets/episode_5.gif)
