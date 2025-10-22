

   function o=My_FNN(Weights, x)

% Df = readmatrix('dataset.csv');
% 
% i_25 = Df(:,3) == 25;
% 
% d_25 = Df(i_25,:);
% 
% i_50 = Df(:,3) == 50;
% 
% i_75 = Df(:,3) == 75;
% 
% i_100 = Df(:,3) == 100;
% 
% i_150 = Df(:,3) == 150;
% 
% i_125 = Df(:,3) == 125;
% i_175 = Df(:,3) == 175;
% 
% 
% d_50 = Df(i_50,:);
% d_75 = Df(i_75,:);
% d_100 = Df(i_100,:);
% d_125 = Df(i_125,:);
% d_150 = Df(i_150,:);
% d_175 = Df(i_175,:);
% 
% TrainingSet= [d_25; d_50; d_75; d_100; d_150];
% TestingSet= [d_125; d_175];
% 
% 
% x = TrainingSet(:,1:4);
% actual = TrainingSet(:,6);
% 
% 
%  Weights = rand(1,491);
a1 = Weights(:,1:10);
a2 = Weights(:,11:20);
a3 = Weights(:,21:30);
a4 = Weights(:,31:40);
w1 = [a1;a2;a3;a4];
% 
b1 = Weights(:,41:60);b2 = Weights(:,61:80);b3 = Weights(:,81:100);b4 = Weights(:,101:120);b5 = Weights(:,121:140);b6 = Weights(:,141:160);b7 = Weights(:,161:180);b8 = Weights(:,181:200);b9 = Weights(:,201:220);b10 = Weights(:,221:240);
% b11 = Weights(:,285:302);b12 = Weights(:,303:320);b13 = Weights(:,321:338);b14 = Weights(:,339:356);b15 = Weights(:,357:374);b16 = Weights(:,375:392);b17 = Weights(:,393:410);b18 = Weights(:,411:428);
% b19 = Weights(:,429:446);b20 = Weights(:,447:464);b21 = Weights(:,465:482);b22 = Weights(:,483:500);b23 = Weights(:,501:518);b24 = Weights(:,519:536);b25 = Weights(:,537:554);b26 = Weights(:,555:572);
w2 = [b1;b2;b3;b4;b5;b6;b7;b8;b9;b10];
% 
c1 = Weights(:,241:250);c2 = Weights(:,251:260);c3 = Weights(:,261:270);c4 = Weights(:,271:280);c5 = Weights(:,281:290);c6 = Weights(:,291:300);c7 = Weights(:,301:310);c8 = Weights(:,311:320);c9 = Weights(:,321:330);
c10 = Weights(:,331:340);c11 = Weights(:,341:350);c12 = Weights(:,351:360);c13 = Weights(:,361:370);c14 = Weights(:,371:380);c15 = Weights(:,381:390);c16 = Weights(:,391:400);c17 = Weights(:,401:410);c18 = Weights(:,411:420);
c19 = Weights(:,421:430);c20 = Weights(:,431:440);
w3 = [c1;c2;c3;c4;c5;c6;c7;c8;c9;c10;c11;c12;c13;c14;c15;c16;c17;c18;c19;c20];

% 
% 
w4 = Weights(:,441:450);
B1 = Weights(:,451:460);
B2 = Weights(:,461:480);
B3 = Weights(:,481:490);
B4 = Weights(:,491);

% bias = rand(1,3);
% w1 = 0.1*rand(10,4);
% w2 = 0.1*rand(20,10);
% w3 = 0.1*rand(10,20);
% w4 = 0.1*rand(1,10);
    H1 = w1'*x' + B1';
    OH1 = tanh(H1);
  

    H2 = w2'*OH1+B2';
    OH2 = tanh(H2);

    H3 = w3'*OH2 + B3';
    OH3 = tanh(H3);

    OH4 = w4*OH3 + B4;
    o = tanh(OH4);
    
%  Inter = mean(o'- actual).^2;
    end
