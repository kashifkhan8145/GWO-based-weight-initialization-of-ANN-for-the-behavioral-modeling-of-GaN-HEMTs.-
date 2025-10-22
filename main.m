%  Traning Feed-forward Neural Networks using Grey Wolf Optimizer   %
%                                                                   %
%  Developed in MATLAB R2011b(7.13)                                 %
%                                                                   %
%  Author and programmer: Seyedali Mirjalili                        %
%                                                                   %
%         e-Mail: ali.mirjalili@gmail.com                           %
%                 seyedali.mirjalili@griffithuni.edu.au             %
%                                                                   %
%       Homepage: http://www.alimirjalili.com                       %
%                                                                   %
%   Main paper: S. Mirjalili,How effective is the Grey Wolf         %
%               optimizer in training multi-layer perceptrons       %
%              Applied Intelligece, in press, 2015,                 %
%               http://dx.doi.org/10.1007/s10489-014-0645-7         %
%                                                                   %

clear 
clc
tic

SearchAgents_no=50; % Number of search agents
Max_iteration=15; % Maximum numbef of iterations

% Load details of the selected benchmark function
fobj=@GWO_NN;   
lb=-1;
ub=1;
dim=491;

% Srat traning using GWO
[Best_MSE,Best_NN,cg_curve]=GWO(SearchAgents_no,Max_iteration,lb,ub,dim,fobj);

% Draw the convergence curve
% figure('Position',[500 500 660 290])
% semilogy(cg_curve,'Color','r')
% hold on
% title('Convergence curve')
% xlabel('Iteration');
% ylabel('MSE');
% 
% axis tight
% grid off
% box on
% legend('GWO')

W=Best_NN(1:440);
B=Best_NN(441:491);
y=toc;
Time_Of_GWO = y/60;
[MRE_25,MRE_50,MRE_75,MRE_100,MRE_125,MRE_150,MRE_175,Training_MSE,Testing_MSE,MAE_Training,MAE_Testing,R_Squared_Training,R_Squared_Testing,MSE_Extrapolation,MAE_Extrapolation,R_Squared_Extrapolation,Time_Of_NN,MRE_Simulated]=Final_NN(Best_NN);
