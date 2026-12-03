"""Publication figures from the same tables used for inference."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from .data import TENORS, WEEKS
from .evaluation import MODELS

COLORS = dict(zip(MODELS, ["#525b66","#cb6618","#5987ad","#b39460","#00796a"]))


def figures(curves, frames, summary, tenor_rmse, daily, out):
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"figure.dpi":120, "savefig.dpi":150, "font.size":9,
                         "axes.spines.top":False, "axes.spines.right":False})
    def save(fig, name, title):
        fig.suptitle(title, fontsize=14, fontweight="bold")
        fig.tight_layout(rect=(0,0,1,.94))
        fig.savefig(out / (name+".png"), bbox_inches="tight")
        plt.close(fig)

    fig, (a,b) = plt.subplots(1,2,figsize=(11,4),gridspec_kw={"width_ratios":[1.7,1]})
    for tenor in ["3M","2Y","10Y","20Y"]:
        a.plot(curves.index,curves[tenor],label=tenor,lw=1)
    a.axvspan(frames["test"].date.min(),curves.index.max(),alpha=.12,color="#00796a",label="Test period")
    a.set_ylabel("Yield (%)")
    a.legend(ncol=3,fontsize=8)
    for date in [curves.loc[:"2021"].index[-1],curves.loc[:"2022"].index[-1],curves.index[-1]]:
        b.plot(TENORS,curves.loc[date,TENORS],marker=".",label=date.date())
    b.set(xlabel="Maturity",ylabel="Yield (%)")
    b.tick_params(axis="x",rotation=45)
    b.legend(fontsize=8)
    save(fig,"yield-curves","Philippine government yields and curve snapshots")

    fig, axes=plt.subplots(1,2,figsize=(10,4),sharey=True)
    for ax, split in zip(axes, frames):
        tab=summary.loc[split]
        for model in MODELS:
            ax.plot(range(4),tab[model],marker="o",color=COLORS[model],label=model)
        ax.set(xticks=range(4),xticklabels=["1M","3M","6M","12M"],title=split.title(),xlabel="Horizon")
    axes[0].set_ylabel("Mean tenor RMSE (percentage points)")
    axes[0].legend(fontsize=8)
    save(fig,"rmse","Forecast error by horizon")

    fig, axes=plt.subplots(2,1,figsize=(10,5.5))
    gain=(100*(1-tenor_rmse.Kalman/tenor_rmse.RW)).unstack("tenor")[TENORS]
    lim=max(1,gain.abs().max().max())
    for ax,split in zip(axes,frames):
        matrix=gain.loc[split]
        ax.imshow(matrix,cmap="RdBu",vmin=-lim,vmax=lim,aspect="auto")
        ax.set(xticks=range(11),xticklabels=TENORS,yticks=range(4),yticklabels=["1M","3M","6M","12M"],title=split.title())
        for (i,j),v in np.ndenumerate(matrix.to_numpy()):
            ax.text(j,i,f"{v:.1f}",ha="center",va="center",color="white" if abs(v)>.65*lim else "black")
    save(fig,"tenor-gain","RMSE reduction against the random walk (%)")

    fig, axes=plt.subplots(2,2,figsize=(11,5),sharey=True)
    for ax,h in zip(axes.flat,WEEKS):
        for split,frame in frames.items():
            w=frame.loc[(~frame.is_future)&(frame.horizon_m==h)].groupby("date").issued_weight.mean()
            ax.plot(w.index,w,label=split,lw=1)
        ax.axhline(.3,ls="--",color="gray",lw=.8)
        ax.set(title=f"{h}M horizon",ylim=(0,.32),ylabel="XGBoost weight")
    axes.flat[0].legend()
    save(fig,"issued-weights","Mean issued weight across eleven maturities")

    fig, axes=plt.subplots(2,2,figsize=(11,6))
    for ax,h in zip(axes.flat,WEEKS):
        tab=daily.loc[("test",h)].reset_index().set_index("target_date")
        for model in ["RW","Fixed","Kalman"]:
            ax.plot(tab.index,tab[model].cumsum(),color=COLORS[model],label=model)
        if tab.index.min().year==2022:
            ax.axvspan(tab.index.min(),min(tab.index.max(),tab.index.min().replace(month=12,day=31)),color="grey",alpha=.12)
        ax.set(title=f"{h}M horizon",ylabel="Cumulative loss (pp²)")
        ax.tick_params(axis="x",rotation=20)
    axes.flat[0].legend()
    save(fig,"cumulative-loss","Test loss by realization date • shading marks 2022")

    fig,axes=plt.subplots(3,1,figsize=(10,7),sharex=True)
    sample=frames["test"].query("is_future == False and horizon_m == 6")
    for ax,tenor in zip(axes,["3M","5Y","10Y"]):
        z=sample.loc[sample.tenor==tenor].sort_values("target_date")
        for name,label,color in [("y_true","Observed","#141b29"),("RW","Random walk",COLORS["RW"]),("Kalman","Kalman",COLORS["Kalman"])]:
            ax.plot(z.target_date,z[name],label=label,color=color,lw=1)
        ax.set(title=f"{tenor} maturity",ylabel="Yield (%)")
    axes[0].legend(ncol=3)
    save(fig,"realizations","Six-month forecasts aligned to realization dates")

    fig,axes=plt.subplots(1,2,figsize=(8,3.8))
    for ax,split in zip(axes,frames):
        p=summary.loc[split,["p_vs_RW","p_vs_Fixed"]].to_numpy()
        ax.imshow(p,cmap="Blues_r",vmin=0,vmax=1,aspect="auto")
        ax.set(xticks=[0,1],xticklabels=["vs RW","vs fixed"],yticks=range(4),yticklabels=["1M","3M","6M","12M"],title=split.title())
        for (i,j),v in np.ndenumerate(p):
            ax.text(j,i,f"{v:.3f}",ha="center",va="center",color="white" if v<.5 else "black")
    save(fig,"dm","Two-sided DM p-values • Bartlett HAC")
