
% function [MRE_25,MRE_50,MRE_75,MRE_100,MRE_125,MRE_150,MRE_175,Training_MSE,Testing_MSE,MAE_Training,MAE_Testing,R_Squared_Training,R_Squared_Testing,MSE_Extrapolation,MAE_Extrapolation,R_Squared_Extrapolation,Time_Of_NN,MRE_Simulated]=Final_NN(Best_NN)
tic

Df = readmatrix('dataset.csv');
i_25 = Df(:,3) == 25;

d_25 = Df(i_25,:);
i_50 = Df(:,3) == 50;
i_75 = Df(:,3) == 75;

i_100 = Df(:,3) == 100;

i_150 = Df(:,3) == 150;

i_125 = Df(:,3) == 125;
i_175 = Df(:,3) == 175;
d_50 = Df(i_50,:);
d_75 = Df(i_75,:);
d_100 = Df(i_100,:);
d_125 = Df(i_125,:);
d_150 = Df(i_150,:);
d_175 = Df(i_175,:);

TrainingSet= [d_25; d_50; d_75; d_100; d_150]; 
TestingSet= [d_125; d_175];
Extrapolation = d_175;
MRE_Set = [d_25; d_50; d_75; d_100;d_125;d_150;d_175];

TrainingInputs= TrainingSet(:,1:4)';

S_Parameters = 7; % put this value from 5 to 12 
TrainingOutputs = TrainingSet(:,S_Parameters)';

% Best_NN = rand(1,491);

Neurons_layer1 = 10;
Neurons_layer2 = 20;
Neurons_layer3 = 10;
a1 = Best_NN(:,1:10);
a2 = Best_NN(:,11:20);
a3 = Best_NN(:,21:30);
a4 = Best_NN(:,31:40);
w1 = [a1;a2;a3;a4];
% 
b1 = Best_NN(:,41:60);b2 = Best_NN(:,61:80);b3 = Best_NN(:,81:100);b4 = Best_NN(:,101:120);b5 = Best_NN(:,121:140);b6 = Best_NN(:,141:160);b7 = Best_NN(:,161:180);b8 = Best_NN(:,181:200);b9 = Best_NN(:,201:220);b10 = Best_NN(:,221:240);
% b11 = Best_NN(:,285:302);b12 = Best_NN(:,303:320);b13 = Best_NN(:,321:338);b14 = Best_NN(:,339:356);b15 = Best_NN(:,357:374);b16 = Best_NN(:,375:392);b17 = Best_NN(:,393:410);b18 = Best_NN(:,411:428);
% b19 = Best_NN(:,429:446);b20 = Best_NN(:,447:464);b21 = Best_NN(:,465:482);b22 = Best_NN(:,483:500);b23 = Best_NN(:,501:518);b24 = Best_NN(:,519:536);b25 = Best_NN(:,537:554);b26 = Best_NN(:,555:572);
w2 = [b1;b2;b3;b4;b5;b6;b7;b8;b9;b10];
% 
c1 = Best_NN(:,241:250);c2 = Best_NN(:,251:260);c3 = Best_NN(:,261:270);c4 = Best_NN(:,271:280);c5 = Best_NN(:,281:290);c6 = Best_NN(:,291:300);c7 = Best_NN(:,301:310);c8 = Best_NN(:,311:320);c9 = Best_NN(:,321:330);
c10 = Best_NN(:,331:340);c11 = Best_NN(:,341:350);c12 = Best_NN(:,351:360);c13 = Best_NN(:,361:370);c14 = Best_NN(:,371:380);c15 = Best_NN(:,381:390);c16 = Best_NN(:,391:400);c17 = Best_NN(:,401:410);c18 = Best_NN(:,411:420);
c19 = Best_NN(:,421:430);c20 = Best_NN(:,431:440);
w3 = [c1;c2;c3;c4;c5;c6;c7;c8;c9;c10;c11;c12;c13;c14;c15;c16;c17;c18;c19;c20];

% 
% 
w4 = Best_NN(:,441:450);
B1 = Best_NN(:,451:460);
B2 = Best_NN(:,461:480);
B3 = Best_NN(:,481:490);
B4 = Best_NN(:,491);
% 

net = feedforwardnet([Neurons_layer1 Neurons_layer2 Neurons_layer3]);
net = configure(net, TrainingInputs, TrainingOutputs);
net.trainParam.epochs=1000;
net.layers{1}.transferFcn = 'logsig';
net.layers{2}.transferFcn = 'logsig';
net.layers{3}.transferFcn = 'logsig';
net.IW{1,1} = w1';
net.LW{2,1} = w2';
net.LW{3,2} = w3';
net.LW{4,3} = w4;
net.b{1} = B1';
net.b{2} = B2';
net.b{3} = B3';
net.b{4} = B4;
net.trainParam.showWindow = false;       % Prevents opening the training GUI
net.trainParam.showCommandLine = true;   % Optional: display training info in the Command Window
net = train(net,TrainingInputs,TrainingOutputs);

tic
% MSE
Train_simulated = net(TrainingInputs);
Training_MSE = perform(net,Train_simulated,TrainingOutputs);
Test_simulated = net(TestingSet(:,1:4)');
Testing_MSE = perform(net,Test_simulated,TestingSet(:,S_Parameters)');
Extrapolation_simulated = net(Extrapolation(:,1:4)');
MSE_Extrapolation = perform(net,Extrapolation_simulated,Extrapolation(:,S_Parameters)');
% MAE
MAE_Training = mae(TrainingOutputs-Train_simulated);
MAE_Testing = mae(TestingSet(:,S_Parameters)'-Test_simulated);
MAE_Extrapolation = mae(Extrapolation(:,S_Parameters)'-Extrapolation_simulated);

% R-Squared %
R_Squared_Training= (1-sum((TrainingOutputs-Train_simulated).^2)/sum((TrainingOutputs-mean(TrainingOutputs)).^2))*100;
R_Squared_Testing= (1-sum((TestingSet(:,S_Parameters)-Test_simulated').^2)/sum((TestingSet(:,S_Parameters)-mean(TestingSet(:,S_Parameters))).^2))*100;
R_Squared_Extrapolation= (1-sum((Extrapolation(:,S_Parameters)-Extrapolation_simulated').^2)/sum((Extrapolation(:,S_Parameters)-mean(Extrapolation(:,S_Parameters))).^2))*100;

f=toc;
Time_Of_Prediction = f/60;
% MRE
MRE_Simulated = net(MRE_Set(:,1:4)');

M_1 = abs((MRE_Simulated(:,1:20852) - MRE_Set(1:20852,S_Parameters)')./MRE_Set(1:20852,S_Parameters)');
index1 = M_1==Inf;
MRE_25 = (sum(M_1(index1==0)))*100/20852;

M_2 = abs((MRE_Simulated(:,20853:38897) - MRE_Set(20853:38897,S_Parameters)')./MRE_Set(20853:38897,S_Parameters)');
index2 = M_2==Inf;
MRE_50 = (sum(M_2(index2==0)))*100/18045;

M_3 = abs((MRE_Simulated(:,38898:55338) - MRE_Set(38898:55338,S_Parameters)')./MRE_Set(38898:55338,S_Parameters)');
index3 = M_3==Inf;
MRE_75 = (sum(M_3(index3==0)))*100/16441;

M_4 = abs((MRE_Simulated(:,55339:70175) - MRE_Set(55339:70175,S_Parameters)')./MRE_Set(55339:70175,S_Parameters)');
index4 = M_4==Inf;
MRE_100 = (sum(M_4(index4==0)))*100/14837;

M_5 = abs((MRE_Simulated(:,70176:82606) - MRE_Set(70176:82606,S_Parameters)')./MRE_Set(70176:82606,S_Parameters)');
index5 = M_5==Inf;
MRE_125 = (sum(M_5(index5==0)))*100/12431;

M_6 = abs((MRE_Simulated(:,82607:93834) - MRE_Set(82607:93834,S_Parameters)')./MRE_Set(82607:93834,S_Parameters)');
index6 = M_6==Inf;
MRE_150 = (sum(M_6(index6==0)))*100/11228;

M_7 = abs((MRE_Simulated(:,93835:103057) - MRE_Set(93835:103057,S_Parameters)')./MRE_Set(93835:103057,S_Parameters)');
index7 = M_7==Inf;
MRE_175 = (sum(M_7(index7==0)))*100/9223;

x=toc;
Time_Of_NN = x/60;

  % end