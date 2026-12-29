rotation<-read.csv("rotation.csv")
mshape<-read.csv("mshape.csv")
sdev <- read.csv("sdev.csv")

#ここに主成分得点を入れる.24次元まで．
#pcscore<- c(-2,0,0, rep(0,21))#　分析した関数の最大値のxnの座標を代入
pcscore<- c(2,-1.43,0.85, rep(0,21))#　分析した関数の最大値のxnの座標を代入　第２主成分の符号は逆にしてね

#rep(0,21)は24次元のうち２１次元は０として考える。

#主成分軸に沿って変化させたときの係数
coef <- t(pcscore* sdev) %*% t(rotation)+mshape

#座標データの点の数
npoints <- 100
p <- (0:npoints)/npoints*(2*pi)

#X,Y座標の準備
xcor <- numeric(npoints+1)
ycor <- numeric(npoints+1)

for(i in 1:100){
  xcor <- xcor + cos(i*p)*coef[i+200,1] + sin(i*p)*coef[i+300,1]
  ycor <- ycor + cos(i*p)*coef[i,1] + sin(i*p)*coef[i+100,1]
}

plot(xcor,ycor, type="l")

#theta = ほげほげ
#xcor = np.cos(theta)*xcor - np.sin(theta)*ycor
#ycor = np.sin(theta)*xcor + np.cos(theta)*ycor
