"""Family and one line for every method."""
_T = """
combination|VA|the app's old standard: force and sound for the contact, likelihood ratio and pops for the borders, all layers grouped again at every pause
combination|VA + picture features|VA with the texture numbers of ROCKET added to its 7 color numbers
combination|CUSUM + picture features|CUSUM on color and ROCKET numbers together
combination|Vote of four|VA, ROCKET, CUSUM and Bayesian change points vote on every moment
picture|ROCKET|48 random filters slide over the wavelet picture
picture|MiniRocket|fixed small filters with many thresholds on the wavelet picture
picture|LBP|local binary patterns: is a point brighter than its neighbours?
picture|HOG|directions of the edges in the wavelet picture
picture|Haralick|which grey levels stand next to each other? contrast, evenness, disorder ...
picture|Gabor filters|waves of several directions and widths laid over the picture
picture|Tamura texture|coarseness, contrast and direction of the picture, as people see it
picture|Scattering transform|wavelets of the wavelet picture: how fast does each band flicker?
picture|Blocks (speaker recognition)|the picture is described block by block, as in speaker recognition
picture|Video background model|every band has its own usual value; what does not fit is a new scene
picture|Mumford-Shah|the picture is made of few smooth pieces
picture|Felzenszwalb|regions of the picture are joined if their border is weaker than their inside
picture|SLIC superpixels|the picture is cut into small patches of similar color
picture|Watershed|borders are the ridges between valleys of the picture
sound numbers|Band levels|the 26 band levels as they are
sound numbers|Cepstrum (MFCC)|the shape of the spectrum, as in speech recognition
sound numbers|Gammatone (GFCC)|the same with filters like those of the ear
sound numbers|PLP|the shape of the spectrum as the ear hears it
sound numbers|Spectral contrast|peaks against valleys in every band
sound numbers|Spectral flux|how much the spectrum has changed since the last moment
sound numbers|Spectral kurtosis|which bands contain short bursts?
sound numbers|Teager-Kaiser energy|energy that also counts how fast it swings
sound numbers|Wavelet packets|energy in the branches of a wavelet tree
sound numbers|AR model divergence|two prediction models, before and after: do they differ?
sound numbers|Adaptive filter (RLS)|a filter predicts the next moment; the borders are where it fails
sound numbers|Echo state network|a fixed random network with memory describes the sound
complexity|Permutation entropy|how orderly do ups and downs follow each other?
complexity|Sample entropy|how often does a short pattern come back?
complexity|Higuchi fractal dimension|how rough is the curve?
complexity|Recurrence (RQA)|how often, and for how long, does a state come back?
needle and events|Only the pops|borders only where the needle breaks through
needle and events|Needle events (pops per s)|how many crackles per second, and how strong
needle and events|Acoustic emission hits|hits, their length, strength and rate, as in material testing
needle and events|Needle force model|a new layer begins when the force on the needle drops
needle and events|Brain electrode method|features that find brain regions during an operation
needle and events|STA/LTA (earthquakes)|short average against long average
needle and events|AIC picker (earthquakes)|the moment that divides the signal best into before and after
needle and events|Wavelet maxima (soil)|edges that stay visible at all scales, as in soil probing
needle and events|Joining neighbours (soil)|the most similar neighbours are joined again and again, as in soil layers
change detector|CUSUM|what is too far from the layer so far gives votes, enough votes are a border
change detector|Page-Hinkley|CUSUM against the running average
change detector|Shiryaev-Roberts|sums up the odds of all possible starting points
change detector|EWMA chart|a smoothed value leaves its band
change detector|Z-score|how many standard deviations away from the usual?
change detector|MCUSUM (Crosier)|CUSUM for many numbers at once
change detector|Hotelling T2 chart|distance from the layer so far, all numbers together
change detector|HDDM|are the averages of old and new different, with Hoeffding's bound?
change detector|ADWIN|a window that shrinks when its two halves differ
change detector|KSWIN|Kolmogorov-Smirnov test between old and new
change detector|Nonparametric CPM|rank test at every possible border
change detector|FOCuS|CUSUM for all sizes of change at once
change detector|ChangeFinder|surprise of a forgetting model, smoothed twice
change detector|Likelihood ratio|one sound or two? asked in one step
change detector|Bayesian change points|since when has this layer been going on?
change detector|BOCPDMS|the same with several models at once
change detector|NEWMA|two averages with different memory drift apart
change detector|Kernel Scan-B (MMD)|kernel distance between old and new
change detector|Online kernel CUSUM|kernel distance, summed up as votes
change detector|Conformal martingale|a bet against "nothing has changed" that wins
change detector|Half-space trees|random trees learn the usual; a new layer is unusual
change detector|Subspace tracking (Oja)|the sound leaves the directions known so far
change detector|Kalman innovation test|a Kalman filter is surprised for too long
change detector|FLOSS (matrix profile)|few neighbours in time point across a border
change detector|ClaSS|how well can before and after be told apart?
change detector|Self-similarity (Foote)|a checkerboard slides along the self-similarity picture
change detector|RuLSIF|the ratio of two densities, estimated directly
change detector|Singular spectrum (SST)|the main shapes before and after differ
change detector|DISTBIC / BIC|is a second model worth its price?
Markov model|HMM|hidden Markov model that learns while it runs
Markov model|HMM + pops|the same, a pop makes a change likely
Markov model|HMM, many paths|several explanations are kept until later
Markov model|HMM, many paths + pops|the same with pops
Markov model|Semi-Markov (HSMM)|a tissue has a usual length
Markov model|Sticky HDP-HMM|unknown number of tissues, with a tendency to stay
Markov model|Switching Kalman (IMM)|one Kalman filter per tissue, the best one wins
Markov model|Particle filter|many guesses at once, good ones multiply
moment by moment|No borders at all|every insertion gets one tissue; only for comparison
moment by moment|Online k-means|every moment goes to the nearest centre
moment by moment|Gaussian mixture|centres with a width of their own
moment by moment|Dirichlet mixture|new centres appear when needed
moment by moment|Variational DP mixture|the same, computed another way
moment by moment|DP-means|k-means that opens a new centre when all are too far
moment by moment|Leader clustering|the first one of a group is its leader
moment by moment|Fuzzy c-means (stream)|a moment can belong to several groups
moment by moment|RPCL|the second best centre is pushed away
moment by moment|Kohonen map (SOM)|a grid of centres that learn together
moment by moment|Growing Neural Gas|a net of centres that grows
moment by moment|SOINN|the same with its own noise filter
moment by moment|GWR|a net that grows when required
moment by moment|ART|resonance: does the moment fit well enough to a known group?
moment by moment|ECM (evolving clusters)|circles that grow up to a limit
moment by moment|AutoCloud (TEDA)|clouds by typicality and eccentricity
moment by moment|BIRCH|a tree of small summaries
moment by moment|CluStream|small summaries with time stamps, then k-means
moment by moment|ClusTree|a tree of fading summaries
moment by moment|DenStream|dense groups of fading summaries
moment by moment|DBSTREAM|summaries that share their moments are joined
moment by moment|D-Stream|dense cells of a grid
moment by moment|EDMStream|peaks of the density
moment by moment|pcStream|groups with main directions, and the order in which they come
moment by moment|HPStream|every group has its own important directions
moment by moment|SOStream|summaries that attract each other
moment by moment|CEDAS|summaries joined to a graph
moment by moment|evoStream|summaries, grouped by evolution in the pauses
moment by moment|StreamKM++|a small sample of all moments, then k-means
moment by moment|StrAP (affinity)|messages between moments choose the examples
moment by moment|Chinese Whispers|neighbours take over the label that they hear most
"""
FAMILY, TEXT = {}, {}
for _l in _T.strip().splitlines(): _f, _n, _t = _l.split("|"); FAMILY[_n], TEXT[_n] = _f, _t
if __name__ == "__main__":
    import methods as M; print(len(TEXT), set(M.ALL) - set(TEXT), set(TEXT) - set(M.ALL))
