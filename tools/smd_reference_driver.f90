program smd_reference_driver
  implicit none
  integer, parameter :: nat=3
  integer :: icds, ian(nat), i
  real(8) :: c(3,nat), dcds(3,nat), x(100000), gcds, areacds

  ! Water geometry in bohr, matching smd_crosscheck.cpp in Angstrom.
  ian=(/8,1,1/)
  c=0d0
  c(1,2)=1.43233673d0
  c(2,2)=1.1074d0
  c(1,3)=-1.43233673d0
  c(2,3)=1.1074d0
  x=0d0
  icds=1
  call cdsset(icds,gcds,areacds,nat,c,ian,dcds,x,0d0,0d0,0d0,0d0,0d0,0d0)
  print '(A,F20.12)', 'fortran-smd-cds-kcal-mol=',gcds
  print '(A,F20.12)', 'fortran-smd-exposed-area-A2=',areacds
  do i=1,nat
    print '(A,I2,3F20.12)', 'fortran-cds-gradient ',i,dcds(:,i)
  enddo
  ! Methanol descriptors: alpha, beta, aromaticity, gamma,
  ! halogenicity, and refractive index.
  x=0d0
  icds=2
  call cdsset(icds,gcds,areacds,nat,c,ian,dcds,x,0.43d0,0.47d0,0.0d0,31.77d0,0.0d0,1.3288d0)
  print '(A,F20.12)', 'fortran-methanol-smd-cds-kcal-mol=',gcds
  print '(A,F20.12)', 'fortran-methanol-exposed-area-A2=',areacds
end program smd_reference_driver
