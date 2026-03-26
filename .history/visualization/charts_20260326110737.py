import matplotlib.pyplot as plt
import seaborn as sns

class Charts:

    def heatmap(self,data):
        fig,ax = plt.subplots()
        sns.heatmap(data.corr(),annot=True,ax=ax)
        return fig

    def scatter(self,data):
        fig,ax = plt.subplots()
        sns.scatterplot(x=data["study_hours"],y=data["score"],ax=ax)
        return fig

    def lifestyle_chart(self,data):
        fig,ax = plt.subplots()
        data.mean().plot(kind="bar",ax=ax)
        return fig