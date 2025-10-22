function o=GWO_NN(solution)

Df = readmatrix('dataset.csv');

i_25 = Df(:,3) == 25;

d_25 = Df(i_25,:);

i_50 = Df(:,3) == 50;

i_75 = Df(:,3) == 75;

i_100 = Df(:,3) == 100;

i_150 = Df(:,3) == 150;

% i_125 = Df(:,3) == 125;

% i_175 = Df(:,3) == 175;


d_50 = Df(i_50,:);
d_75 = Df(i_75,:);
d_100 = Df(i_100,:);
% d_125 = Df(i_125,:);
d_150 = Df(i_150,:);
% d_175 = Df(i_175,:);

TrainingSet= [d_25; d_50; d_75; d_100; d_150];
% TestingSet= [d_125; d_175];


TrainingInputs = TrainingSet(:,1:4);

TrainingInputs(:,1) = (TrainingInputs(:,1)- min(TrainingInputs(:,1)))/(max(TrainingInputs(:,1))-min(TrainingInputs(:,1)));
TrainingInputs(:,2) = (TrainingInputs(:,2)- min(TrainingInputs(:,2)))/(max(TrainingInputs(:,2))-min(TrainingInputs(:,2)));
TrainingInputs(:,3) = (TrainingInputs(:,3)- min(TrainingInputs(:,3)))/(max(TrainingInputs(:,3))-min(TrainingInputs(:,3)));
TrainingInputs(:,4) = (TrainingInputs(:,4)- min(TrainingInputs(:,4)))/(max(TrainingInputs(:,4))-min(TrainingInputs(:,4)));

TrainingOutputs= TrainingSet(:,5:12); 

% Real_S11 = TrainingOutputs(:,4); % change this from 1 to 8
S_Param = 4; % change this from 1 to 8
Actual_Output = (TrainingOutputs(:,S_Param)- min(TrainingOutputs(:,S_Param)))/(max(TrainingOutputs(:,S_Param))-min(TrainingOutputs(:,S_Param)));



% for pp=1:10
    Simulated_Value=My_FNN(solution,TrainingInputs);

    o=mean((Actual_Output-Simulated_Value').^2);
   


end