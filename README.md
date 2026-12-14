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
  <figcaption> Fig.1 This is a plot of the energies of the eigenstates of the 1D chain. The doubling (except the ends) seen in this is because of the way I plot the energies in increasing order. They correspond to the positive and negative wavevectors of the same magnitude, but due to the range of the first Brillouin Zone the highest and lowest values only appear once. The values from the analytical solution match the computed ones exactly. </figcaption>
</figure>

<figure> 
  <img src = "Images/1D chain bandstructure (full BZ).png" style = "width:600px; height:450px"> 
  <figcaption> Fig.2 This is a plot of the band structure of the 1D chain over the first Brillouin Zone. This looks pretty similar to the energy spectrum as it is essentially the band structure folded on itself over the origin. The way I've plotted it makes it so. Not a general thing by any means. Another reason is the simplicity of the system, with only one symmetry direction. </figcaption>
</figure>

Changes: In a lot of places I changed "np.array(range(x))" to the more succinct "np.arange(x)"

## <a href="2D linearized square lattice (with periodic boundary conditions).py"> 2D square lattice </a>
This was the next step up. The same one electron system, scaled up into 2D (In hindsight, a Kagome lattice would have been a more appropriate system). Once again, the idea was to have a uniform hopping parameter for both directions, restricted to nearest neighbour. From here on out, I left it out of the code.

The linearization was a necessity to make things work with the standard matrix solvers. Otherwise, the matrix from of the Hamiltonian would be a 4D object for a 2D lattice. That was decently challenging task for me back in the day to figure out. This allows the Hamiltonian to be solved as a 2D matrix and I could then extract the information from it.

### Why does the linearization work?
Give details here!

<figure> 
  <img src = "Images/2D square lattice (with PBC) energy spectrum.png" style = "width:600px; height:450px"> 
  <figcaption> Fig.3 This is a plot of the energies of the eigenstates of the 2D square lattice. Once again, the values from the analytical solution match the computed ones exactly, which partly makes discerning the two plots more difficult. The flatness at the centre might be due to the the Cos + Cos = 0 solutions. There should be 40 of them. Will check and update. (Note for self: perhaps an "error" plot might be more illustrative to show the close matching. Useful for the magnetic monopole system as well.) </figcaption>
</figure>

<figure> 
  <img src = "Images/2D square lattice (with PBC) bandstructure.png" style = "width:600px; height:450px"> 
  <figcaption> Fig.4 This is a plot of the band structure of the 2D square lattice. The behaviour along both the axes of the lattice (reciprocal lattice to be accurate) is identical. This is due to the rotational symmetry of the lattice. </figcaption>
</figure>


The program for this system is now using Numba. It was something I started using and accounting for while programming the next system, so I included the details there.

## <a href="2D linearized square lattice (in uniform magnetic field).py"> 2D square lattice in uniform magnetic field</a>
This system has a uniform magnetic field perpendicular to the lattice. This results in some very distinctive Landau level like eigenfunctions, with the electron density concentrated around the edges. This is the last well-known system I explored before moving on to newer ideas. The highlight from this system was the recreation of <a href="https://en.wikipedia.org/wiki/Hofstadter%27s_butterfly">Hofstatder butterfly</a>. It is essentially a plot of how the energy levels change as the magnetic flux ratio. I essentially ploted them as a band for each energy level so that it's evolution can be followed clearly.

This was where I originally started to include Numba in my code. I rewrote the code to optimise it for Numba's nopython mode. This is one of the reasons for the Hamiltonian builder being a function. The key differnce to the Hamiltonian function in this program and the rest is calling the matrix eigenvector solver within the Hamiltonian function. This allows Numba to be useful as the Hamiltonian is solved for various magnetic flux ratios to get the numbers for the Hofstadter butterfly. Otherwise, putting the solver within the Hamiltonian function slows down the computation slighlty. Another differce is that I used numpy linalg module instead of the scipy linalg for this program as only the numpy linalg is compatible with Numba. I used scipy linalg elsewhere because it is more flexible and is better for playing around with.

<figure> 
  <img src = "Images/2D square lattice (with uniform magnetic field) bandstructure (60x60).png" style = "width:600px; height:450px"> 
  <figcaption> Fig.5 This is a plot of the band structure of the 2D square lattice with a uniform magnetic field. The behaviour along both the axes of the lattice (reciprocal lattice to be accurate) is identical. This is due to the rotational symmetry of the lattice.  </figcaption>
</figure>

<figure> 
  <img src = "Images/2D square lattice (with uniform magnetic field) bandstructure (Flux Ratio 0.5pi) (60x60).png" style = "width:600px; height:450px"> 
  <figcaption> Fig.6 This is a plot of the band structure of the 2D square lattice with a uniform magnetic field, specifically at flux ratio 0.5pi. I am not sure abouut why there are flat blocks in along Gamma to X and X to M </figcaption>
</figure>

<figure> 
  <img src = "Images/Hofstatder butterfly (20x20 lattice) with labels.png" style = "width:600px; height:450px">
  <figcaption> Fig.7 This is a plot of the energy levels against varying magnetic flux ratio for a 20x20 lattice. This was originally discovered by Douglas Hofstadter and is an example of fractal structure. </figcaption>
</figure>


### Questions I have about this
I've not looked at these questions yet, but I think they are interesting:
1. Is there an analytical solution for the energy spectrum? Is it possible for an arbitrary magnetic flux ratio?
2. Why does energy of the ground state rise as the magnetic flux ratio gets closer to pi?
3. In terms of computational efficiency, what is the optimal L (lattice size) vs g (gradations in B)? What allows you to see the nicest Hofstadter butterfly for the effort it in?
4. I need to read more about the Hofstadter butterfly. What does it represent beyond what it says on the label? Is there a reason for the fractal nature?


## <a href="n-gon Chain.py"> N-gon chain</a>

## <a href="2D linearized square lattice (with a magnetic monopole in plane).py"> 2D square lattice with a magnetic monopole in the plane</a>

## <a href="2D linearized square lattice (with monopole lattice).py"> 2D square lattice with a monopole lattice in the interstices</a>

## <a href="3D linearized pyrochlore lattice.py"> 3D linearized pyrochlore lattice </a>

## <a href="3D linearized pyrochlore lattice (with magnetic monopole lattice).py"> 3D linearized pyrochlore lattice with a magnetic monopole lattice </a>

## <a href="Calculating Chern Number.py"> Calculating the Chern Number </a>

## <a href="Bott Index.py"> Calculating the Bott Index </a>





