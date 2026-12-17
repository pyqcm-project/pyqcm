import pyqcm

clus = cluster_model(4, n_bath=6, name='clus')
clus.new_operator('eb1', 'one-body', [(5, 5, 1), (15, 15, 1), (7, 7, 1), (17, 17, 1), (9, 9, 1), (19, 19, 1)])
clus.new_operator('eb2', 'one-body', [(6, 6, 1), (16, 16, 1), (8, 8, 1), (18, 18, 1), (10, 10, 1), (20, 20, 1)])
clus.new_operator('tb1', 'one-body', [(1, 5, 1), (11, 15, 1), (2, 7, 1), (12, 17, 1), (3, 9, 1), (13, 19, 1)])
clus.new_operator('tb2', 'one-body', [(1, 6, 1), (11, 16, 1), (2, 8, 1), (12, 18, 1), (3, 10, 1), (13, 20, 1)])

clus0 = cluster(clus, ((-1, -1, 0), (0, 1, 0), (1, 0, 0), (0, 0, 0)), pos=(1, 0, 0))
clus1 = cluster(clus, ((1, 1, 0), (0, -1, 0), (-1, 0, 0), (0, 0, 0)), pos=(-1, 0, 0))

model = lattice_model('graphene_4_2C', [clus0, clus1], ((4, 2, 0), (2, -2, 0)), lattice=((1, -1, 0), (2, 1, 0)))

model.interaction_operator('U')
model.hopping_operator('t', (-1, 0, 0), 1, orbitals=(1, 2))
model.hopping_operator('t', (0, -1, 0), 1, orbitals=(1, 2))
model.hopping_operator('t', (1, 1, 0), 1, orbitals=(1, 2))
model.set_target_sectors(['R0:N10:S0', 'R0:N10:S0'])


model.set_parameters("""
    U=4.0
    U_1=1.0*U
    U_2=1.0*U
    eb1_1=1.0
    eb1_2=1.0*eb1_1
    eb2_1=-1.0*eb1_1
    eb2_2=1.0*eb2_1
    mu=0.5*U
    mu_1=1.0*mu
    mu_2=1.0*mu
    t=1.0
    t_1=1.1
    t_2=0.9
    tb1_1=0.5
    tb1_2=-1.0*tb1_1
    tb2_1=1.0*tb1_1
    tb2_2=-1.0*tb2_1
""")
