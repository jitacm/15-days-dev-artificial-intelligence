"""Actual triangular cyclical learning rate and validation-based checkpointing."""
import copy
import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.linear_model import SGDRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.utils.validation import check_is_fitted

def triangle(epoch,half_cycle=8,low=.0005,high=.008):
    phase=(epoch%(2*half_cycle))/half_cycle
    return low+(high-low)*(1-abs(phase-1))

class CyclicSGDRegressor(RegressorMixin,BaseEstimator):
    def __init__(self,epochs=96,half_cycle=8,low=.0005,high=.008,alpha=.001,seed=42):
        self.epochs=epochs
        self.half_cycle=half_cycle
        self.low=low
        self.high=high
        self.alpha=alpha
        self.seed=seed

    def fit(self,X,y,X_val=None,y_val=None):
        if self.epochs<1 or self.half_cycle<1 or self.low<=0 or self.high<self.low:
            raise ValueError("Invalid cyclical learning settings")
        X,y=np.asarray(X),np.asarray(y,dtype=float)
        self.target_scaler_=StandardScaler().fit(y.reshape(-1,1))
        z=self.target_scaler_.transform(y.reshape(-1,1)).ravel()
        est=SGDRegressor(loss="squared_error",penalty="l2",alpha=self.alpha,learning_rate="constant",
                         eta0=self.low,shuffle=False,random_state=self.seed)
        rng=np.random.default_rng(self.seed)
        self.history_=[]
        best_loss=float("inf")
        best=None
        for i in range(self.epochs):
            lr=triangle(i,self.half_cycle,self.low,self.high)
            est.set_params(eta0=lr)
            order=rng.permutation(len(y))
            est.partial_fit(X[order],z[order])
            row={"epoch":i+1,"learning_rate":lr}
            for name,xx,yy in [("train",X,y),("validation",X_val,y_val)]:
                if xx is None: continue
                yy=np.asarray(yy)
                pred=self.target_scaler_.inverse_transform(est.predict(xx).reshape(-1,1)).ravel()
                row[f"{name}_mae"]=float(mean_absolute_error(yy,pred))
                row[f"{name}_rmse"]=float(np.sqrt(mean_squared_error(yy,pred)))
                row[f"{name}_r2"]=float(r2_score(yy,pred))
            loss=row.get("validation_mae",row["train_mae"])
            self.history_.append(row)
            if loss<best_loss:
                best_loss=loss
                best=copy.deepcopy(est)
                self.selected_epoch_=i+1
        self.estimator_=best
        self.n_features_in_=X.shape[1]
        return self

    def predict(self,X):
        check_is_fitted(self,"estimator_")
        return self.target_scaler_.inverse_transform(self.estimator_.predict(X).reshape(-1,1)).ravel()
