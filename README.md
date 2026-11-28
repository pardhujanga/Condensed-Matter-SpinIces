# Condensed-Matter-SpinIces
This is the code I wrote during my internship with the Theory of Condensed Matter group in the Cavendish Laboratory in 2023. I originally tracked this code on a different GitHub profile, but as that was associated with my university email, I lost access to it after graduation (I was not adequately prepared for the loss of that email).

Anyways, there are a decent number of files on here and the gist of it is that each one represents an attempt, some successful and some unsuccessful, in adding complexity to the system I had studied until that point. The last file is not my code and is my supervisor's. I've kept it as a reference.

## The Goal
The question the project aimed to answer was "What do electrons do around magnetic monopoles?" This was taken to be in the context of a condensed matter system, i.e. in a lattice. But I was quite new to the subject, not having done much condensed matter at all. So, I started by learning about the tight-binding model and slowly built up to the goal. There is only one electron in the systems I worked on.

The system was inspired by Spin Ice, which is a system observed in Pyrochlores, where the location of the spins matches that of H atoms in Water Ice. These can have effective magnetic monopoles in them which is what brought up the question of how electrons in a lattice behave around them.

The rest of the README will explain my attempts in chronological order, while also including questions which popped up as I was recently tidying up my code.

## The approach
The code is for solving and studying the Hamiltonian of the systems. This is the represented here as a matrix with the basis being the basis of the lattice. I used the standard solvers from NumPy and SciPy to obtain the eigenvalues (energies of eigenstate in this case) along with the eigenfunctions (I say eigenvectors or eigenfunctions interchangeably in this write up). At the start, 


## <a href="1D Chain.py"> 1D Chain </a>
This is the simplest system that can be studied in Condensed Matter. Just a chain of atoms connected in a line. The electron can be fixed in place on one of the atoms or, it can have chance of hopping onto the neighbours. Usually, it is chosen that the electron only hops onto the nearest neighbours. This is controlled by a hopping parameter 't'. Given that I was working on a monoatomic lattice (i.e. all atoms are of the same kind), I used a uniform 't' and it needs no explicit appearance in the code. But I did include it for clarity in the first one.

