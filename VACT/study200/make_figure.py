from figure200 import *
rows = pickle.load(open(os.path.join(CACHE2, "rows.pkl"), "rb"))
draw_figure(rows, os.path.join(HOME, "..", "out2", "ranking_200.png"), 8, "The 200 best online methods for telling tissues apart by needle sound",
 ["old = 5 marked recordings (rubber, foam, sponge, cardboard) and 40 sessions glued from them. new = 8 recordings (apple, squishy), opened only after every method and every setting had been frozen and pushed to GitHub.",
  "231 methods were tested, the best 200 are listed. Neighbours in the list are practically equal: a difference of less than about 6 points can be luck. And a good place on the old recordings hardly predicts a good place on the new ones (rank correlation 0.05)."])
