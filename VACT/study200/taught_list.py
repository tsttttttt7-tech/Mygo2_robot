"""The list of the taught methods: name -> (class, settings, source, what it is)"""
import taught as t
from taught import river, sk, vw
R = lambda d, a, b: (d, a, b, "log"); W = lambda d, a, b: (d, a, b, "whole"); RIDGE = R(1., .01, 100.); WIDTH = R(1., .3, 3.)
def _ovr(f): 
    from river import multiclass
    return lambda p, K: multiclass.OneVsRestClassifier(f(p))
def _r(path, **kw):
    def f(p, K):
        import importlib; m, c = path.rsplit(".", 1); a = {k: (v(p) if callable(v) else v) for k, v in kw.items()}; return getattr(importlib.import_module("river." + m), c)(**a)
    return f
def _tree(p):
    from river import tree; return tree.HoeffdingTreeClassifier(grace_period=int(p["grace"]), delta=p["delta"], leaf_prediction="nba")
def _soft(p):
    from river import linear_model, optim; return linear_model.SoftmaxRegression(optimizer=optim.SGD(p["rate"]), l2=p["l2"])
def _optim(n):
    def f(p):
        from river import linear_model, optim; o = {"ftrl": lambda: optim.FTRLProximal(alpha=p["rate"], l1=p["l1"], l2=1.), "adam": lambda: optim.Adam(p["rate"])}[n](); return linear_model.LogisticRegression(optimizer=o)
    return f
def _sgd(loss, **kw):
    def f(p, K):
        from sklearn.linear_model import SGDClassifier; return SGDClassifier(loss=loss, alpha=p["alpha"], random_state=0, **kw)
    return f
def _knn(p, K):
    from river import neighbors; return neighbors.KNNClassifier(n_neighbors=int(p["k"]), engine=neighbors.LazySearch(window_size=int(p["window"])))
def _binary(p, K):
    from river import naive_bayes, preprocessing; return preprocessing.Binarizer(threshold=0.) | naive_bayes.BernoulliNB(alpha=p["alpha"])
def _binned(p, K):
    from sklearn.naive_bayes import ComplementNB; return ComplementNB(alpha=p["alpha"])
def _codes(p, K):
    from river import multiclass, linear_model, optim; return multiclass.OutputCodeClassifier(linear_model.LogisticRegression(optim.SGD(p["rate"])), code_size=int(p["size"]), coding_method="random", seed=1)
def _pairs(p, K):
    from river import multiclass, linear_model, optim; return multiclass.OneVsOneClassifier(linear_model.LogisticRegression(optim.SGD(p["rate"])))
def _stack(p, K):
    from river import ensemble, naive_bayes, tree, linear_model, optim; return ensemble.StackingClassifier([naive_bayes.GaussianNB(), tree.HoeffdingTreeClassifier(grace_period=50), linear_model.SoftmaxRegression(optim.SGD(p["rate"]))], meta_classifier=linear_model.SoftmaxRegression(optim.SGD(p["rate"])))
def _bnn(p, K):
    from sklearn.linear_model import SGDClassifier; return SGDClassifier(loss="log_loss", alpha=p["alpha"], average=True, learning_rate="constant", eta0=p["rate"], random_state=0)
G = {"grace": W(50, 20, 200), "delta": R(1e-3, 1e-7, 1e-1)}; N = {"many": W(8, 4, 12)}; ens = lambda c, **kw: river(_r("ensemble." + c, model=_tree, n_models=lambda p: int(p["many"]), seed=1, **kw))
TAUGHT = {
 "Nearest class mean": (t.Ncm, {}, "own", "every tissue = the average of its examples; the nearest average wins"),
 "LDA (online)": (t.Lda, {"shrink": R(.05, .001, .9)}, "own, equals scikit-learn", "Gauss curve per tissue, the same shape for all, updated with every example"),
 "QDA (online)": (t.Qda, {"shrink": R(.1, .003, .95)}, "own, equals scikit-learn", "Gauss curve per tissue, each with its own shape"),
 "Gaussian naive Bayes": (river(_r("naive_bayes.GaussianNB")), {}, "river", "every number is judged by itself with a Gauss curve"),
 "Histogram naive Bayes": (t.HistogramBayes, {"bins": W(8, 4, 24)}, "own", "every number is judged by itself with a histogram"),
 "Bernoulli naive Bayes": (river(_binary), {"alpha": R(1., .1, 10.)}, "river", "only asks: is every number above or below its average?"),
 "Complement naive Bayes": (sk(_binned, low=1), {"alpha": R(1., .01, 10.)}, "scikit-learn", "judges by how badly a sound fits to all other tissues"),
 "Mixture per class": (t.ClassMixture, {"radius": R(1.2, .6, 3.), "many": W(6, 2, 12)}, "own", "several Gauss curves per tissue, founded when needed"),
 "Random ferns": (t.Fern, {"ferns": W(40, 15, 80), "depth": W(5, 3, 8)}, "own", "groups of random yes/no questions with a table"),
 "Softmax regression (SGD)": (river(lambda p, K: _soft(p)), {"rate": R(.02, .002, .3), "l2": R(1e-3, 1e-5, 1e-1)}, "river", "linear, one step downhill per example"),
 "Logistic regression (FTRL)": (river(_ovr(_optim("ftrl"))), {"rate": R(.1, .01, 1.), "l1": R(.1, .001, 3.)}, "river", "linear, Google's follow-the-regularized-leader"),
 "Logistic regression (Adam)": (river(_ovr(_optim("adam"))), {"rate": R(.01, .001, .1)}, "river", "linear, step size adapts itself"),
 "Averaged SGD": (sk(_bnn), {"alpha": R(1e-3, 1e-5, 1e-1), "rate": R(.02, .002, .3)}, "scikit-learn", "linear; the average of all steps is used"),
 "Online Newton step": (t.Softmax2, {"a": R(1., .05, 30.)}, "own", "linear, uses the curvature of the error"),
 "Linear SVM (Pegasos type)": (sk(_sgd("hinge")), {"alpha": R(1e-3, 1e-5, 1e-1)}, "scikit-learn", "widest margin between the tissues, one step per example"),
 "Modified Huber": (sk(_sgd("modified_huber")), {"alpha": R(1e-2, 1e-4, .3)}, "scikit-learn", "like SVM, but wild examples count less"),
 "Perceptron": (river(_ovr(lambda p: __import__("river.linear_model", fromlist=["x"]).Perceptron(l2=p["l2"]))), {"l2": R(1e-3, 1e-5, 1e-1)}, "river", "the oldest: learns only from mistakes (1958)"),
 "Passive-aggressive (PA-II)": (river(_ovr(lambda p: __import__("river.linear_model", fromlist=["x"]).PAClassifier(C=p["C"], mode=2))), {"C": R(.01, 1e-4, 1.)}, "river", "no change if right, otherwise just enough"),
 "ALMA": (river(_ovr(lambda p: __import__("river.linear_model", fromlist=["x"]).ALMAClassifier(alpha=p["alpha"]))), {"alpha": (.9, .5, .99, "lin")}, "river", "approximates the widest margin step by step"),
 "MIRA": (t.Mira, {"C": R(.01, 1e-4, 1.)}, "own", "smallest change that puts the right tissue ahead by a margin"),
 "AROW": (t.Arow, {"r": R(10., .1, 1000.)}, "own", "knows how sure it is of every weight"),
 "Soft confidence-weighted": (t.Scw, {"C": R(.05, .002, 1.), "sure": R(.7, .1, 2.)}, "own", "changes unsure weights more, bounded"),
 "Second-order perceptron": (t.SecondOrder, {"a": R(10., .5, 200.)}, "own", "perceptron in whitened space"),
 "Bayesian probit": (t.BayesProbit, {"beta": R(3., .5, 20.)}, "own", "linear, every weight is a Gauss curve"),
 "Recursive least squares": (t.Rls, {"ridge": RIDGE}, "own, equals ridge regression", "exact linear regression on the tissue, updated with every example"),
 "OS-ELM": (t.OsElm, {"neurons": W(60, 20, 150), "ridge": RIDGE, "steep": R(1., .3, 4.)}, "own, equals batch solution", "random neurons, the output is solved exactly"),
 "Random Fourier features": (t.Fourier, {"neurons": W(100, 40, 200), "ridge": R(.1, .001, 10.), "width": WIDTH}, "own", "imitates a Gauss kernel with random waves"),
 "RBF network": (t.Rbf, {"width": WIDTH, "ridge": R(.1, .001, 10.)}, "own", "bumps on typical examples"),
 "Neural network (online)": (t.Network, {"neurons": W(16, 6, 48), "rate": R(.01, .001, .05)}, "own", "one hidden layer, trained example by example"),
 "Forgetron": (t.Forgetron, {"width": WIDTH, "fade": (.99, .9, 1., "lin")}, "own", "kernel perceptron that forgets old mistakes"),
 "Projectron": (t.Projectron, {"width": WIDTH, "eta": R(.1, .01, .5)}, "own", "kernel perceptron with projection"),
 "NORMA (kernel SVM)": (t.Norma, {"width": WIDTH, "rate": R(.2, .02, 1.), "decay": R(.01, .001, .1)}, "own", "support vector machine that learns online"),
 "Kernel RLS": (t.Krls, {"width": WIDTH, "eta": R(.1, .01, .5), "ridge": R(.1, .001, 3.)}, "own", "exact kernel regression on a small dictionary"),
 "Probabilistic neural net": (t.Parzen, {"width": R(.7, .2, 2.)}, "own", "a bump on every stored example"),
 "k nearest neighbours": (river(_knn), {"k": W(9, 1, 40), "window": W(500, 100, 1000)}, "river", "asks the most similar stored examples"),
 "SAM-kNN": (t.SamKnn, {"k": W(7, 1, 30)}, "own", "neighbours from a short and a long memory"),
 "LVQ1": (t.Lvq, {"rate": R(.05, .005, .3), "each": W(4, 1, 10)}, "own", "a few prototypes per tissue, pulled and pushed"),
 "GLVQ": (t.Glvq, {"rate": R(.05, .005, .3), "each": W(4, 1, 10)}, "own", "LVQ along a cost function"),
 "GRLVQ": (t.Grlvq, {"rate": R(.05, .005, .3), "each": W(4, 1, 10)}, "own", "LVQ that learns which numbers matter"),
 "Robust soft LVQ": (t.Rslvq, {"rate": R(.1, .01, .5), "each": W(4, 1, 10), "width": R(.7, .3, 2.)}, "own", "LVQ as a mixture of probabilities"),
 "ILVQ": (t.Ilvq, {"radius": R(.8, .3, 2.), "rate": R(.3, .03, 1.)}, "own", "LVQ that founds prototypes itself"),
 "Fuzzy ARTMAP": (t.ArtMap, {"vigilance": (.7, .3, .95, "lin"), "rate": (1., .1, 1., "log")}, "own", "growing boxes with vigilance"),
 "eClass0 (fuzzy rules)": (t.EClass, {"radius": R(.8, .3, 2.)}, "own", "evolving fuzzy rules"),
 "ALMMo-0": (t.Almmo, {"radius": R(.5, .2, 1.)}, "own", "clouds of data around prototypes"),
 "Hyperdimensional computing": (t.Hyper, {"rate": R(.3, .03, 1.), "width": WIDTH}, "own", "very long random codes, added up"),
 "Hoeffding tree": (river(lambda p, K: _tree(p)), G, "river", "decision tree that grows with the stream"),
 "Hoeffding adaptive tree": (river(_r("tree.HoeffdingAdaptiveTreeClassifier", grace_period=lambda p: int(p["grace"]), delta=lambda p: p["delta"], seed=1)), G, "river", "tree that replaces old branches"),
 "Extremely fast decision tree": (river(_r("tree.ExtremelyFastDecisionTreeClassifier", grace_period=lambda p: int(p["grace"]), delta=lambda p: p["delta"], min_samples_reevaluate=40)), G, "river", "tree that corrects its splits"),
 "LAST tree": (river(_r("tree.LASTClassifier")), {}, "river", "tree that splits when a change detector fires"),
 "Stochastic gradient tree": (river(_ovr(lambda p: __import__("river.tree", fromlist=["x"]).SGTClassifier(delta=p["delta"], grace_period=int(p["grace"]), lambda_value=.1))), {"delta": R(1e-3, 1e-7, 1e-1), "grace": W(50, 20, 200)}, "river", "tree that is grown by gradients"),
 "Adaptive random forest": (river(_r("forest.ARFClassifier", n_models=lambda p: int(p["many"]), grace_period=lambda p: int(p["grace"]), seed=1)), {**N, "grace": W(30, 15, 100)}, "river", "many trees with drift alarms"),
 "Mondrian forest (AMF)": (river(_r("forest.AMFClassifier", n_estimators=lambda p: int(p["many"]), step=lambda p: p["step"], seed=1)), {**N, "step": R(1., .1, 5.)}, "river", "random trees, all depths averaged"),
 "Online bagging": (ens("BaggingClassifier"), {**G, **N}, "river", "many trees, each hears another mixture"),
 "ADWIN bagging": (ens("ADWINBaggingClassifier"), {**G, **N}, "river", "bagging, trees are renewed on alarm"),
 "Leveraging bagging": (ens("LeveragingBaggingClassifier", w=lambda p: p["w"]), {**G, **N, "w": R(6., 1., 10.)}, "river", "bagging with stronger mixing"),
 "Online AdaBoost": (ens("AdaBoostClassifier"), {**G, **N}, "river", "the next tree learns from the mistakes of the last"),
 "ADWIN boosting": (ens("ADWINBoostingClassifier"), {**G, **N}, "river", "boosting with drift alarms"),
 "BOLE": (ens("BOLEClassifier"), {**G, **N}, "river", "boosting for changing streams"),
 "Streaming random patches": (ens("SRPClassifier"), {"grace": W(50, 20, 200), "delta": R(1e-3, 1e-7, 1e-1), "many": W(6, 3, 10)}, "river", "trees on random parts of numbers and examples"),
 "Stacking": (river(_stack), {"rate": R(.02, .002, .3)}, "river", "one learner judges the answers of three others"),
 "Output codes": (river(_codes), {"rate": R(.05, .005, .5), "size": W(8, 4, 16)}, "river", "every tissue gets a binary code"),
 "One against one": (river(_pairs), {"rate": R(.05, .005, .5)}, "river", "one linear judge per pair of tissues"),
 "Vowpal Wabbit": (vw(lambda p, K: f"--oaa {K} --loss_function logistic -l {p['rate']:.4g}"), {"rate": R(.5, .02, 5.)}, "vowpalwabbit", "linear, with adaptive, normalized, invariant steps"),
 "Vowpal Wabbit neural": (vw(lambda p, K: f"--oaa {K} --nn {int(p['neurons'])} --loss_function logistic -l {p['rate']:.4g}"), {"rate": R(.2, .02, 2.), "neurons": W(8, 3, 24)}, "vowpalwabbit", "the same with a small hidden layer"),
 "Error-correcting tournament": (vw(lambda p, K: f"--ect {K} --error {int(p['error']) - 1} -l {p['rate']:.4g}"), {"rate": R(.5, .02, 5.), "error": W(2, 1, 4)}, "vowpalwabbit", "tissues play a tournament"),
 "Dynamic weighted majority": (t.Majority, {"beta": (.5, .3, .9, "lin"), "period": W(20, 5, 80)}, "own", "learners that err lose their vote"),
 "Learn++.NSE": (t.LearnNse, {"block": W(150, 60, 300), "slope": R(.5, .1, 2.)}, "own", "one learner per block of time"),
 "Hedge (five experts)": (t.Hedge, {"rate": R(.05, .005, .5)}, "own", "five different learners, weighted by their mistakes"),
}
