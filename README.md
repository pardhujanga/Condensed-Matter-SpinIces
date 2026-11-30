# Condensed-Matter-SpinIces
This is the code I wrote during my internship with the Theory of Condensed Matter group in the Cavendish Laboratory in 2023. I originally tracked this code on a different GitHub profile, but as that was associated with my university email, I lost access to it after graduation (I was not adequately prepared for the loss of that email).

Anyways, there are a decent number of files on here and the gist of it is that each one represents an attempt, some successful and some unsuccessful, in adding complexity to the system I had studied until that point. The last file is not my code and is my supervisor's. I've kept it as a reference.

## The Goal
The question the project aimed to answer was "What do electrons do around magnetic monopoles?" This was taken to be in the context of a condensed matter system, i.e. in a lattice. But I was quite new to the subject, not having done much condensed matter at all. So, I started by learning about the tight-binding model and slowly built up to the goal. There is only one electron in the systems I worked on.

The system was inspired by Spin Ice, which is a system observed in Pyrochlores, where the location of the spins matches that of H atoms in Water Ice. These can have effective magnetic monopoles in them which is what brought up the question of how electrons in a lattice behave around them. There was also the possibility of a Quantum Spin Liquid arising in some of the systems.

The rest of the README will explain my attempts in chronological order, while also including questions which popped up as I was recently tidying up my code.

## The approach
The code is for solving and studying the Hamiltonian of the systems. This is the represented here as a matrix with the basis being the basis of the lattice. I used the standard solvers from NumPy and SciPy to obtain the eigenvalues (energies of eigenstate in this case) along with the eigenfunctions (I say eigenvectors or eigenfunctions interchangeably in this write up). I started with the simplest possible system of a line of atoms, just to get a footing in programming such a system. I also used the analytical solution to benchmark the solutions I got from my program to check if the Hamiltonian was correct. I then did the same for the 2D square lattice with periodic boundary conditions and the one with a uniform magnetic field. Then I had one with a magnetic monopole and eventually a monopole lattice. I wanted to study their band structures, especially for the lattice, but my program for that was not good. I have now fixed it and included images of their band structures. The 3D pyrochlore lattice were too small to properly study while compiling the code in a reasonable amount of time, so both of those were abandoned. I will include details of the issues with them in the relevant sections. 

After that, I pivoted the project based on discussions with my supervisor and ideas based on my conversations with the group. The idea was to conduct study of how disorder (of the locations of monopoles) affects the behaviour of the system in 2D and also if I could implement any topological indicators such as a Chern Number and the Bott Index for the systems. I was very unfamiliar with those concepts, so I basically did a little bit of reading and ended up with some undeveloped code. My plan now is to develop that code in the next few weeks and see what comes of it.


## <a href="1D Chain.py"> 1D Chain </a>
This is the simplest system that can be studied in Condensed Matter. Just a chain of atoms connected in a line (but like a chain, as I enforced periodic boundary conditions). The electron can be fixed in place on one of the atoms or, it can have chance of hopping onto the neighbours. Usually, it is chosen that the electron only hops onto the nearest neighbours. This is controlled by a hopping parameter 't'. Given that I was working on a monoatomic lattice (i.e. all atoms are of the same kind), I used a uniform 't' and it needs no explicit appearance in the code. But I did include it for clarity in the first one.

<figure> 
  <img src = "Images/1D Chain energy spectrum.png" style = "width:600px; height:450px"> 
  <figcaption> Fig.1 This is a plot of the energies of the eigenstates of the 1D chain. The doubling (except the ends) seen in this is because of the way I plot the energies in increasing order. They correspond to the positive and negative wavevectors of the same magnitude, but due to the range of the first Brillouin Zone the highest and lowest values only appear once. </figcaption>
</figure>

Changes:

## <a href="2D linearized square lattice (with periodic boundary conditions).py"> 2D square lattice </a>
This was the next step up. The same one electron system, scaled up into 2D (In hindsight, a Kagome lattice would have been a more appropriate system). Once again, the idea was to have a uniform hopping parameter for both directions, restricted to nearest neighbour. From here on out, I left it out of the code.

The linearization.





