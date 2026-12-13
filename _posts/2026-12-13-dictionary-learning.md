---
layout: post
title: A High Schooler's Guide to Dictionary Learning
date: 2026-12-13 11:12:00
description: How a computer learns patterns from a photograph and uses them to rebuild image patches.
tags: Machine-Learning Linear-Algebra Image-Processing
categories: tutorials
meta: 16 min read
related_posts: false
---

You open the photograph in Figure 1 on your laptop and start zooming in. At first it's all familiar: a person in a dark coat, a camera on a tripod, a stretch of grass. A few clicks later, the scene breaks up into little squares of gray. You walk from the coat to the tripod and see something surprising: while the objects are different, some of their small regions have similar edges and lines. Could a computer see these repeated patterns and then use what it finds in one part of the photo to build up another? But there's a catch. You haven't given it any patterns to start with, or even told it what an edge looks like. It's a grid of numbers. That's all.

This is where _dictionary learning_ (DL) comes in [1, 2]. It learns a common collection from the image itself rather than asking us to draw the patterns. Each small region, or _patch_, is approximated by combining only a few of them. The idea goes far beyond our photograph. Learned dictionaries can be used for noise removal [3], image classification [4], and audio analysis [5]. By the end of this post you will have an idea of how a computer learns these patterns and uses them. Better yet, you'll see it recreate bits of our photograph without anyone telling it what a coat is, what a tripod is, what even a blade of grass is.

{% include figure.liquid
   path="assets/img/post-2026-12-13-dl/patch-opening.png"
   alt="A photographer with a tripod and three enlarged patches from the coat, tripod, and grass."
   class="img-fluid rounded"
   zoomable=true
   avoid_scaling=true
   loading="eager"
%}

**Figure 1.** Original photograph and enlarged patches from the coat (1), tripod (2), and grass (3). Each patch is $$ 8\times8 $$ pixels [6].
{: .caption}

## The DL model

Let's describe the data we have before we see how to find patterns in the photograph. Look at one of the enlarged squares in Figure 1. This is an image patch: a little picture represented by an $$ 8\times8 $$ grid of numbers. Call the first patch $$ x_1 $$, and write $$ x_1(p) $$ for the value our model uses at pixel position $$ p $$. We number the 64 positions from left to right, row by row.

Suppose we gather $$ n $$ patches, we have $$ n $$ such pictures, written as $$ x_1(p),x_2(p),\ldots,x_n(p) $$. One may come from the coat, another from the tripod, and another from the grass. These are our known _observations_: different arrangements of numbers describing small regions of the same photo.

Now suppose these patches can be expressed as combinations of patterns from a shared collection. There might be $$ K $$ patterns, including edges at different angles, narrow lines, or small textures. Write them as $$ d_1(p),d_2(p),\ldots,d_K(p) $$, all in the same $$ 8\times8 $$ grid as a patch. We call each pattern an _atom_ and the collection a _dictionary_. Our task is to discover useful patterns from the observed patches. But how do these patterns combine to make a patch?

To see the connection, imagine just two patches and two patterns. Each patch is approximately a combination of the patterns: we multiply each pattern by a weight, then add the results at corresponding pixel positions. Changing the weights changes the patch, while the patterns stay the same. Let $$ a_{ji} $$ be the weight, or _coefficient_, of pattern $$ j $$ in patch $$ i $$. Mathematically, this gives

$$
\begin{aligned}
x_1(p)&\approx a_{11}d_1(p)+a_{21}d_2(p),\\
x_2(p)&\approx a_{12}d_1(p)+a_{22}d_2(p).
\end{aligned}
\tag{1}
$$

The first line says that patch 1 is a bit of pattern 1 scaled by $$ a_{11} $$ and a bit of pattern 2 scaled by $$ a_{21} $$. The second patch combines the same patterns with weights $$ a_{12} $$ and $$ a_{22} $$. If $$ d_1 $$ is an edge pattern, a larger positive coefficient makes that edge more pronounced; a zero coefficient leaves it out. A negative coefficient subtracts the pattern's contribution rather than adding it. Each coefficient scales the _whole_ pattern, so the same weights must work at all 64 pixel positions. We will call this list of weights the patch's _recipe_.

Two patterns only illustrate how the addition works; we do not expect them to describe every patch in the photograph. With $$ K $$ available patterns, the same idea becomes

$$
x_i(p)\approx a_{1i}d_1(p)+a_{2i}d_2(p)+\cdots+a_{Ki}d_K(p),
\qquad i=1,\ldots,n.
\tag{2}
$$

Now consider equation (2). Given the $$ n $$ observed patches $$ x_1(p),\ldots,x_n(p) $$, can we solve for the $$ K $$ shared patterns $$ d_1(p),\ldots,d_K(p) $$? If the coefficients $$ a_{ji} $$ were known, we would have linear equations for the pattern values. But those coefficients are unknown too. We must learn both the patterns and the weights used by each patch. This is the task of DL.

Is it possible to learn both the patterns and their weights? We have $$ 64n $$ observed pixel values and $$ (64+n)K $$ unknowns. Could collecting more patches help? More patches reveal more about the shared patterns, but each new patch also introduces $$ K $$ unknown weights. More importantly, different dictionaries and recipes can produce the same reconstructions. Matching the pixels alone therefore does not tell us which explanation to choose. We need an additional assumption about how the patches use the dictionary. In our DL model, that assumption is _sparsity_.

In simple terms, sparsity means that each patch can be approximated using only a few patterns, so most of its coefficients are zero. For example, a patch containing a clear light-to-dark boundary may need only a few suitable edge-like patterns, rather than a contribution from every atom in the dictionary. A patch of grass may need a different selection and different weights. The dictionary is shared, but each patch uses only a small part of it.

## Sparsity

A patch has a _sparse_ recipe when only a few of its coefficients are nonzero. With 128 atoms, for example, it might use three weights and leave the other 125 at zero. Those three atoms are _active_. Another patch may choose different atoms. The sparsity is in the weights, not the pixel values.

This preference for short recipes also helps us learn the dictionary. For dictionaries of the same size and similar reconstruction accuracy, we prefer the one that uses fewer atoms per patch. Applying this preference across many patches encourages useful shared patterns.

Consider recurring light-to-dark boundaries. A dictionary containing a suitable edge pattern can reuse it in several patches. A dictionary without that pattern may need many atoms to construct the same boundaries. Sparsity favors the first explanation. It also makes a reconstruction easier to inspect because fewer patterns contribute.

Figure 2 makes this idea visible in two dimensions. Each point represents two values, $$ x(1) $$ and $$ x(2) $$; the arrows represent atoms. In A, each point is a multiple of one atom, so the points trace three lines. Even without the arrows, these lines suggest the atoms' directions. In B, each point mixes all three atoms, hiding those obvious clues. Sparse combinations can therefore reveal structure that helps us learn the dictionary.

{% include figure.liquid
   path="assets/img/post-2026-12-13-dl/sparsity-geometry.png"
   alt="Observations lie on three lines with one active atom and spread across the plane with three active atoms."
   class="img-fluid rounded"
   zoomable=true
   avoid_scaling=true
%}

**Figure 2.** With one atom per observation (A), points trace the three atom directions. Using all three atoms at once (B) obscures these lines.
{: .caption}

Using too few atoms can lose detail, so we balance sparsity against reconstruction accuracy. This preference helps guide DL; it does not guarantee a unique dictionary or an easy search.

## A mathematical view of DL

### Vector Algebra

Before rewriting our DL model, let's introduce the notation for working with many numbers at once. If vectors and matrices are already familiar, you can go straight to _DL model using vector algebra_. A _vector_ is an ordered list of numbers. We write it as a column and use a lowercase bold letter:

$$
\mathbf{v}=
\begin{bmatrix}
v_1\\v_2\\\vdots\\v_K
\end{bmatrix}.
$$

The entries $$ v_1,\ldots,v_K $$ are individual numbers, also called _scalars_. A _matrix_ arranges numbers in rows and columns. We use an uppercase bold letter and describe its size as rows $$ \times $$ columns. For example, an $$ m\times K $$ matrix looks like

$$
\mathbf{B}=
\begin{bmatrix}
b_{11}&b_{12}&\cdots&b_{1K}\\
b_{21}&b_{22}&\cdots&b_{2K}\\
\vdots&\vdots&\ddots&\vdots\\
b_{m1}&b_{m2}&\cdots&b_{mK}
\end{bmatrix}.
$$

The entry $$ b_{pj} $$ sits in row $$ p $$, column $$ j $$. Thus the first subscript identifies the row, and the second identifies the column. The _transpose_, marked by a superscript $$ \mathsf T $$, turns each column into a row:

$$
\mathbf{B}^{\mathsf T}=
\begin{bmatrix}
b_{11}&b_{21}&\cdots&b_{m1}\\
b_{12}&b_{22}&\cdots&b_{m2}\\
\vdots&\vdots&\ddots&\vdots\\
b_{1K}&b_{2K}&\cdots&b_{mK}
\end{bmatrix}.
$$

The transposed matrix has $$ K $$ rows and $$ m $$ columns. No values have changed; they have only moved. Likewise, transposing the column vector $$ \mathbf{v} $$ gives the row vector $$ \mathbf{v}^{\mathsf T}=[v_1\ \cdots\ v_K] $$.

Now consider multiplying $$ \mathbf{B} $$ by a matrix $$ \mathbf{C} $$ with $$ K $$ rows and $$ n $$ columns. Their product, $$ \mathbf{F}=\mathbf{B}\mathbf{C} $$, has $$ m $$ rows and $$ n $$ columns. To calculate its entry in row $$ p $$, column $$ i $$, pair row $$ p $$ of $$ \mathbf{B} $$ with column $$ i $$ of $$ \mathbf{C} $$, multiply matching entries, and add:

$$
f_{pi}=b_{p1}c_{1i}+b_{p2}c_{2i}+\cdots+b_{pK}c_{Ki}.
$$

Both lists must have the same length. This is why the number of columns in the first matrix must equal the number of rows in the second.

Multiplying a matrix by a vector follows the same rule: treat the vector as a matrix with one column. Since $$ \mathbf{B} $$ has $$ K $$ columns, $$ \mathbf{B}\mathbf{v} $$ needs $$ K $$ entries in $$ \mathbf{v} $$ and produces a vector with $$ m $$ entries. If $$ \mathbf{b}_j $$ denotes column $$ j $$ of $$ \mathbf{B} $$, we can also write

$$
\mathbf{B}\mathbf{v}=v_1\mathbf{b}_1+\cdots+v_K\mathbf{b}_K.
$$

In this form, multiplication means scaling each column by its corresponding weight and adding the results. This is exactly the operation we need to combine our patterns.

### DL model using vector algebra

Let's use this notation for the photograph. Take patch $$ i $$, read its values from left to right, row by row, and write them in a column called $$ \mathbf{x}_i $$. Do the same for pattern $$ j $$, calling its column $$ \mathbf{d}_j $$:

$$
\mathbf{x}_i=\begin{bmatrix}x_i(1)\\x_i(2)\\\vdots\\x_i(m)\end{bmatrix},
\qquad
\mathbf{d}_j=\begin{bmatrix}d_j(1)\\d_j(2)\\\vdots\\d_j(m)\end{bmatrix},
\qquad m=64.
$$

Both columns have 64 entries because a patch and a pattern have the same $$ 8\times8 $$ size. Writing them as columns does not change their values; we can always arrange them back into squares.

Now place our $$ K $$ pattern columns side by side:

$$
\mathbf{D}=\begin{bmatrix}\mathbf{d}_1&\mathbf{d}_2&\cdots&\mathbf{d}_K\end{bmatrix}.
$$

This is the dictionary matrix. It has $$ m $$ rows, one for each pixel position, and $$ K $$ columns, one for each pattern.

A patch's recipe has one entry for each available pattern's weight. Collect patch $$ i $$'s weights into a column:

$$
\mathbf{a}_i=\begin{bmatrix}a_{1i}\\a_{2i}\\\vdots\\a_{Ki}\end{bmatrix}.
$$

Remember that $$ a_{ji} $$ tells us how much of pattern $$ j $$ to use in patch $$ i $$. For example, $$ a_{2i}=0 $$ means that this patch leaves out the second pattern.

Multiplying $$ \mathbf{D} $$ by $$ \mathbf{a}_i $$ uses this matrix–vector multiplication rule: scale each pattern by its weight, then add. The pixel equations in equation (2) become

$$
\mathbf{x}_i\approx\mathbf{D}\mathbf{a}_i
=a_{1i}\mathbf{d}_1+\cdots+a_{Ki}\mathbf{d}_K.
\tag{3}
$$

Read this as “patch $$ \approx $$ a weighted combination of patterns.” The symbol $$ \approx $$ means “approximately equal”; we are looking for a useful approximation, not necessarily an exact copy. All 64 pixel positions are handled by this one vector equation.

What if we have many patches? Put their vectors side by side in $$ \mathbf{X} $$, and put their recipes in the same order in $$ \mathbf{A} $$:

$$
\mathbf{X}=\begin{bmatrix}\mathbf{x}_1&\cdots&\mathbf{x}_n\end{bmatrix},
\qquad
\mathbf{A}=\begin{bmatrix}\mathbf{a}_1&\cdots&\mathbf{a}_n\end{bmatrix}.
$$

There are $$ n $$ columns in each matrix, one per patch. Each column of $$ \mathbf{X} $$ has $$ m $$ pixel values; each column of $$ \mathbf{A} $$ has $$ K $$ weights. Multiplying $$ \mathbf{D} $$ by each recipe column in $$ \mathbf{A} $$ gives

$$
\underbrace{\mathbf{X}}_{\text{patches}}
\approx
\underbrace{\mathbf{D}}_{\text{patterns}}
\quad
\underbrace{\mathbf{A}}_{\text{recipes}}.
\tag{4}
$$

The first recipe reconstructs the first patch, the second reconstructs the second, and so on. Every recipe uses the same dictionary, but it can select different patterns and give them different weights.

We know $$ \mathbf{X} $$, because it contains our observations. DL must learn both $$ \mathbf{D} $$ and $$ \mathbf{A} $$. We want the reconstructed patches to look close to the originals while using only a few patterns per patch—that is, most weights in each column of $$ \mathbf{A} $$ should be zero. Next, we will turn this preference into a rule the computer can use.

### Balancing reconstruction accuracy and sparsity

How do we turn that goal into something an algorithm can work with? We need to judge two things: how closely the reconstructed patches match the observations, and how much the recipes use the dictionary.

For the first, subtract the reconstruction from the data, square every entry, and add the results. This is written as $$ \lVert\mathbf{X}-\mathbf{D}\mathbf{A}\rVert_F^2 $$, the squared _Frobenius norm_ of the error matrix. A smaller value means a closer fit.

For the second, we could count the nonzero coefficients directly, but searching through all possible selections of atoms quickly becomes difficult. A common alternative is to add up the coefficients' absolute values [2]. This is called an $$ \ell_1 $$ penalty. It charges for both positive and negative weights, so a contribution must improve the fit enough to justify its cost.

We combine these terms into a score called $$ \mathcal{L}(\mathbf{D},\mathbf{A}) $$. The positive number $$ \lambda $$ controls the strength of the coefficient penalty. The symbol $$ \sum $$ means to add the terms over the indicated indices; here we add over all patterns $$ k $$ and patches $$ i $$.

We also limit each atom's length, written $$ \lVert\mathbf{d}_k\rVert_2 $$, to at most one. This length is the square root of the sum of the atom's squared entries. Together, the score and length limit are

$$
\mathcal{L}(\mathbf{D},\mathbf{A})
=
\frac12\lVert\mathbf{X}-\mathbf{D}\mathbf{A}\rVert_F^2
+\lambda\sum_{k=1}^{K}\sum_{i=1}^{n}|a_{ki}|,
\qquad
\lVert\mathbf{d}_k\rVert_2\leq1.
\tag{5}
$$

The factor $$ 1/2 $$ simply makes the later updates cleaner. A larger $$ \lambda $$ puts more pressure on the model to leave patterns out, potentially losing detail.

The $$ \ell_1 $$ penalty encourages sparsity rather than imposing a fixed number of nonzeros. It is not the same as counting active atoms, but it can make weak contributions exactly zero. The coefficient update in the next section will show how.

Without the length limit, we could double an atom and halve its coefficients: the reconstruction would stay the same, but the penalty would decrease. Bounding the length prevents this shortcut.

## An algorithm for DL

Now that we have a score, we can use it to improve our dictionary and its recipes. The idea is to take turns: keep the patterns unchanged while adjusting the weights, then keep the weights unchanged while adjusting the patterns. This back-and-forth process is called _alternating optimization_ [2, Sec. 2]. Each round uses all the training patches.

To get started, choose $$ K $$ nonzero training patches and divide each by its length, so its new length is one. These patches form our first dictionary. All weights start at zero.

Let's follow the first pattern, $$ \mathbf{d}_1 $$, and decide how much of it to use in patch $$ i $$. This means choosing its weight, $$ a_{1i} $$. First, subtract the contributions of the other patterns from the patch. Call what remains $$ \mathbf{e}_i $$, the _residual_:

$$
\mathbf{e}_i=\mathbf{x}_i-\bigl(a_{2i}\mathbf{d}_2+\cdots+a_{Ki}\mathbf{d}_K\bigr).
\tag{6}
$$

The first pattern's job is to help explain this remainder. We measure their match by multiplying corresponding pixel values and adding the results. In vector notation, this is $$ \mathbf{d}_1^{\mathsf T}\mathbf{e}_i $$. It gives us a single number to help choose the weight.

For a pattern of length one, this match would be the best-fitting weight if there were no sparsity penalty. The penalty pulls it toward zero. For example, with $$ \lambda=0.2 $$, a match of $$ 0.8 $$ gives $$ 0.8-0.2=0.6 $$, while a match of $$ 0.1 $$ becomes zero. Negative values move toward zero too: $$ -0.8 $$ becomes $$ -0.6 $$. We call this operation _soft thresholding_, written $$ S_\lambda $$: move a number toward zero by $$ \lambda $$, but stop at zero. This is how a pattern with a weak contribution gets left out of the recipe.

That was the length-one case. For any nonzero pattern, we also account for its size by dividing by its squared length. The arrow $$ \leftarrow $$ means “replace the old value,” so we write the update as

$$
a_{1i}\leftarrow\frac{S_\lambda\!\left(\mathbf{d}_1^{\mathsf T}\mathbf{e}_i\right)}{\lVert\mathbf{d}_1\rVert_2^2}.
\tag{7}
$$

With everything else held fixed, this weight gives the lowest score in equation (5): it balances a close match to the patch against the cost of using a large weight. If the pattern is zero, set its weight to zero instead of dividing by zero.

Once we have adjusted the weights across all patches, we keep them fixed and work on the patterns themselves. Return to pattern 1 and recalculate the remainders $$ \mathbf{e}_1,\ldots,\mathbf{e}_n $$ using the latest dictionary. Every patch that uses this pattern now helps determine its new shape. If each weight were one, we could simply average the remainders. With the actual weights $$ a_{11},\ldots,a_{1n} $$, the best fit before applying the length limit is

$$
\mathbf{d}_1\leftarrow\frac{a_{11}\mathbf{e}_1+\cdots+a_{1n}\mathbf{e}_n}{a_{11}^2+\cdots+a_{1n}^2}.
\tag{8}
$$

The weights allow different patches to use the pattern by different amounts, with either sign. We then check its length. If it is greater than one, divide the new pattern by its length; otherwise keep it as it is. If no patch uses the pattern, all its weights are zero, so we skip this update and leave it unchanged.

The same steps work for every other pattern. Each time, form the remainder by subtracting the contributions of all the other patterns. In each round, go through the weights a few times, then through the patterns once, always using the latest values. Stop when the score barely changes or after a chosen number of rounds. Each completed update can only lower the score or leave it unchanged. Even so, the result need not be the best possible dictionary.

Finding weights for patterns we already have is _sparse coding_. Learning the patterns as well is what makes this DL.

## Try it out

Now you can put DL to work on the photograph in Figure 1. The [DL demo notebook](https://colab.research.google.com/drive/1JaXM4Kw6cWfdWhjH95jb3NLnHwY7szjy?usp=sharing) walks through preparing image patches, learning a dictionary, and reconstructing a region that was not used in training. Run the cells in order to watch the patterns change, then try a different sparsity penalty and see which details remain.

## Conclusion

By now, you should have a clearer picture of the DL problem, why sparsity matters, and how a simple algorithm learns both patterns and weights. For a more advanced look, see Olshausen and Field's study of sparse representations in natural images [1]. You can build on this foundation to explore applications such as image denoising [3], image classification [4], and audio analysis [5]. Keep experimenting with the notebook and see what patterns you can discover!

## References

[1] B. A. Olshausen and D. J. Field, “Emergence of simple-cell receptive field properties by learning a sparse code for natural images,” _Nature_, vol. 381, pp. 607–609, 1996. [doi:10.1038/381607a0](https://doi.org/10.1038/381607a0).

[2] J. Mairal, F. Bach, J. Ponce, and G. Sapiro, “Online learning for matrix factorization and sparse coding,” _Journal of Machine Learning Research_, vol. 11, pp. 19–60, 2010. [Open-access paper](https://www.jmlr.org/papers/v11/mairal10a.html).

[3] M. Elad and M. Aharon, “Image denoising via sparse and redundant representations over learned dictionaries,” _IEEE Transactions on Image Processing_, vol. 15, no. 12, pp. 3736–3745, 2006. [doi:10.1109/TIP.2006.881969](https://doi.org/10.1109/TIP.2006.881969).

[4] J. Mairal, F. Bach, J. Ponce, G. Sapiro, and A. Zisserman, “Supervised dictionary learning,” _Advances in Neural Information Processing Systems_, vol. 21, pp. 1033–1040, 2008. [Open-access paper](https://proceedings.neurips.cc/paper_files/paper/2008/file/c0f168ce8900fa56e57789e2a2f2c9d0-Paper.pdf).

[5] R. Grosse, R. Raina, H. Kwong, and A. Y. Ng, “Shift-invariant sparse coding for audio classification,” _Proceedings of the 23rd Conference on Uncertainty in Artificial Intelligence_, 2007. [Author-hosted paper](https://robotics.stanford.edu/~ang/papers/uai07-shiftinvariantsparsecoding.pdf).

[6] L. Varshney, “Camera,” grayscale photograph, CC0, distributed by scikit-image. [Source and license](https://scikit-image.org/docs/0.25.x/api/skimage.data.html#skimage.data.camera).