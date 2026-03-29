import numpy as np
from pyscf import lo
from scipy.linalg import solve

localize_config = {
    "core_valence": True,  # doesn't do anything yet
    "core_occ_method": "ibo",
    "val_occ_method": "ibo",
    "val_virt_method": "ibo",
    "iao_minbas": "sto-3g",
    "loc_exp": 4,
    "grad_tol": 1e-8,
    "max_iter": 100,
    "ryd_sep": True,  # doesn't do anything yet
    "ryd_classes": True,
    "ryd_canonicalize": False,
    "ryd_postprocess": None,
    "verbose": False,
}


def localize(mol, mo_coeff, fock, localize_config=localize_config):

    atom_string = [mol.atom_symbol(atom_idx) for atom_idx in range(mol.natm)]
    core_info = lo.ibo.MakeAtomInfos()[0]
    ncore = sum([core_info[atom] for atom in atom_string])
    nocc = mol.nelec[0]

    core_valence = localize_config.get("core_valence", True)
    core_occ_method = localize_config.get("core_occ_method", "ibo")
    val_occ_method = localize_config.get("val_occ_method", "ibo")
    val_virt_method = localize_config.get("val_virt_method", "ibo")
    iao_minbas = localize_config.get("iao_minbas", "sto-3g")
    loc_exp = localize_config.get("loc_exp", 4.0)
    grad_tol = localize_config.get("grad_tol", 1e-8)
    max_iter = localize_config.get("max_iter", 100)
    ryd_sep = localize_config.get("ryd_sep", True)
    ryd_classes = localize_config.get("ryd_classes", True)
    ryd_canonicalize = localize_config.get("ryd_canonicalize", True)
    ryd_postprocess = localize_config.get("ryd_postprocess", None)
    verbose = localize_config.get("verbose", False)

    s = mol.intor("int1e_ovlp")
    # fock = mol.build_fock(dm=mo_coeff[:nocc] @ mo_coeff[:nocc].T)

    if core_valence:
        iaos_core = lo.iao.iao(mol, mo_coeff[:, :ncore], minao="sto-3g")
        iaos_val = lo.iao.iao(mol, mo_coeff[:, ncore:nocc], minao="sto-3g")
        nmin_bas = iaos_val.shape[1]

    else:
        iaos = lo.iao.iao(mol, mo_coeff[:, :nocc])
        iaos_val = iaos

    nval = nmin_bas - ncore
    nval_occ = nocc - ncore
    nval_virt = nval - nval_occ

    if verbose:
        print(
            f"nao={mol.nao}, ncore={ncore}, nocc={nocc}, nval={nval}, nval_occ={nval_occ}, nval_virt={nval_virt}, nryd_virt={mol.nao-nmin_bas}"
        )

    if core_occ_method == "ibo":
        mo_coeff_loc_core = lo.ibo.ibo_loc(
            mol,
            mo_coeff[:, :ncore],
            iaos=iaos_core,
            s=s,
            exponent=loc_exp,
            grad_tol=grad_tol,
            max_iter=max_iter,
            verbose=0,
        )
    else:
        print("core_occ_method not implemented, using IBO instead")
        mo_coeff_loc_core = lo.ibo.PM(
            mol, mo_coeff[:, :ncore], iaos=iaos_core, s=s
        ).kernel()

    if val_occ_method == "chol":
        mo_coeff[:, ncore:nocc] = lo.cholesky_mos(mo_coeff[:, ncore:nocc])
    elif val_occ_method == "bf":
        mo_coeff[:, ncore:nocc] = lo.BF(mol, mo_coeff[:, ncore:nocc]).kernel(verbose=0)
    elif val_occ_method == "er":
        mo_coeff[:, ncore:nocc] = lo.ER(mol, mo_coeff[:, ncore:nocc]).kernel(verbose=0)
    elif val_occ_method == "pm":
        mo_coeff[:, ncore:nocc] = lo.PM(mol, mo_coeff[:, ncore:nocc]).kernel(verbose=0)
    elif val_occ_method == "pm_ibo":
        mo_coeff[:, ncore:nocc] = lo.ibo.PipekMezey(
            mol, mo_coeff[:, ncore:nocc], iaos=iaos_val, s=s, exponent=loc_exp
        ).kernel()
    elif val_occ_method == "ibo":
        mo_coeff[:, ncore:nocc] = lo.ibo.ibo_loc(
            mol,
            mo_coeff[:, ncore:nocc],
            iaos=iaos_val,
            s=s,
            exponent=loc_exp,
            grad_tol=grad_tol,
            max_iter=max_iter,
            verbose=0,
        )
    else:
        raise ValueError(f"Unknown valence occupation method: {val_occ_method}")

    ## valence localization:

    s2 = iaos_val.T @ s @ iaos_val
    s21 = iaos_val.T @ s @ mo_coeff[:, ncore:]
    sa = s21.T @ solve(s2, s21, assume_a="pos")

    threshold = 0.2

    # valence occupied:
    # wocc, u = np.linalg.eigh(sa[:(nocc-ncore), :(nocc-ncore)])
    # mo_coeff_loc_val_occ = mo_coeff[:,ncore:nocc] @ u[:,wocc>=threshold]
    # mo_coeff_loc_val_occ = lo.PipekMezey(mol, mo_coeff[:,ncore:nocc]).kernel()
    # mo_coeff_loc_val_occ = lo.ibo.ibo_loc(mol, mo_coeff_loc_val_occ, iaos=iaos_val, s=s, exponent=loc_exp, grad_tol=grad_tol, max_iter=max_iter)

    # just use already localized stuff:
    mo_coeff_loc_val_occ = mo_coeff[:, ncore:nocc]

    # valence virtual:
    wvir, u = np.linalg.eigh(sa[(nocc - ncore) :, (nocc - ncore) :])
    mo_coeff_loc_val_virt = mo_coeff[:, nocc:] @ u[:, wvir >= threshold]

    if val_virt_method == "ibo":
        mo_coeff_loc_val_virt = lo.ibo.ibo_loc(
            mol,
            mo_coeff_loc_val_virt,
            iaos=iaos_val,
            s=s,
            exponent=loc_exp,
            grad_tol=grad_tol,
            max_iter=max_iter,
            verbose=0,
        )
    elif val_virt_method == "pm":
        mo_coeff_loc_val_virt = lo.PipekMezey(mol, mo_coeff_loc_val_virt).kernel(
            verbose=0
        )
    elif val_virt_method == "pm_ibo":
        mo_coeff_loc_val_virt = lo.ibo.PipekMezey(
            mol, mo_coeff_loc_val_virt, iaos=iaos_val, s=s, exponent=loc_exp
        ).kernel(verbose=0)
    elif val_virt_method == "bf":
        mo_coeff_loc_val_virt = lo.BF(mol, mo_coeff_loc_val_virt).kernel(verbose=0)
    else:
        raise ValueError(f"Unknown valence virtual method: {val_virt_method}")

    # print(wocc, '\n', wvir)

    # rydberg virtual:
    mo_coeff_loc_ryd_virt = mo_coeff[:, nocc:] @ u[:, wvir < threshold]
    mo_coeff_loc_ryd_virt = localize_ryd_virtuals(
        mol,
        mo_coeff_loc_ryd_virt,
        fock,
        s,
        ryd_sep=ryd_sep,
        ryd_classes=ryd_classes,
        ryd_canonicalize=ryd_canonicalize,
        verbose=verbose,
    )

    if ryd_postprocess is None:
        pass
    elif ryd_postprocess == "ao_pm":
        my_pm = lo.PM(mol, mo_coeff_loc_ryd_virt)
        my_pm.atomic_pops = mulliken_ao_pop
        my_pm.exponent = 4.0
        mo_coeff_loc_ryd_virt = my_pm.kernel(verbose=0)
    elif ryd_postprocess == "pm":
        my_pm = lo.PM(mol, mo_coeff_loc_ryd_virt)
        my_pm.exponent = 4.0
        mo_coeff_loc_ryd_virt = my_pm.kernel(verbose=0)
    else:
        raise ValueError(f"Unknown ryd_postprocess method: {ryd_postprocess}")

    mo_coeff_loc = np.hstack(
        (
            mo_coeff_loc_core,
            mo_coeff_loc_val_occ,
            mo_coeff_loc_val_virt,
            mo_coeff_loc_ryd_virt,
        )
    )
    return mo_coeff_loc


def mulliken_ao_pop(mol, mo_coeff, method="meta_lowdin", mf=None, s=None):
    nao, nmo = mo_coeff.shape
    s = mol.intor("int1e_ovlp")
    proj = np.empty((nao, nmo, nmo))
    # for i, (b0, b1, p0, p1) in enumerate(mol.offset_nr_by_atom()):
    for p0 in range(mol.nao):
        p1 = p0 + 1
        csc = mo_coeff[p0:p1].T @ s[p0:p1] @ mo_coeff
        proj[p0] = (csc + csc.T) * 0.5
    return proj


from scipy.linalg import solve


def localize_ryd_virtuals(
    mol,
    mo_coeff_loc_ryd_virt,
    fock,
    s,
    ryd_sep=True,
    ryd_classes=True,
    ryd_canonicalize=True,
    verbose=False,
):
    pmol = mol.copy()
    pmol.build(False, False, basis="sto-3g")

    seval, sevec = np.linalg.eigh(s)
    shalf = sevec @ np.diag(np.sqrt(seval)) @ sevec.T
    sminhalf = sevec @ np.diag(1.0 / np.sqrt(seval)) @ sevec.T

    if ryd_classes:
        # separating by atomic filling order:
        classes = [
            ["1s"],
            ["2s", "2p"],
            ["3s", "3p"],
            ["4s", "3d", "4p"],
            ["5s", "4d", "5p"],
            ["6s", "4f", "5d", "6p"],
            ["7s", "5f", "6d", "7p"],
        ]
        # else could be separated by angular momentum:
        # classes = [['1s', '2s', '3s', '4s', '5s', '6s', '7s'], ['2p', '3p', '4p', '5p', '6p', '7p'], ['3d', '4d', '5d', '6d'], ['4f', '5f']]
    else:
        classes = [
            [
                "1s",
                "2s",
                "3s",
                "4s",
                "5s",
                "6s",
                "7s",
                "2p",
                "3p",
                "4p",
                "5p",
                "6p",
                "7p",
                "3d",
                "4d",
                "5d",
                "6d",
                "4f",
                "5f",
            ]
        ]

    if verbose:
        print(
            "starting: mo_coeff_loc_ryd_virt columns:", mo_coeff_loc_ryd_virt.shape[1]
        )

    atom_shell_passed = []
    new_mo_coeff_loc_ryd_virt = np.zeros((mo_coeff_loc_ryd_virt.shape[0], 0))

    for c in classes:
        atom_shell_passed_class = []
        class_mo_coeff_loc_ryd_virt = np.zeros((mo_coeff_loc_ryd_virt.shape[0], 0))
        for i, ao_label in enumerate(mol.ao_labels()):
            atom_n, atom_symbol, shell = ao_label.split()
            if ao_label not in pmol.ao_labels() and shell[:2] in c:
                # print(atom_n, atom_symbol, shell)
                if (int(atom_n), shell[:2]) not in atom_shell_passed:
                    atom_shell_passed.append((int(atom_n), shell[:2]))
                    atom_shell_passed_class.append((int(atom_n), shell[:2]))
                    # print(ao_label)
                    # indexing = mol.search_ao_label(atom_n+' '+atom_symbol+' '+shell[:2])
                    indexing = ao_search(
                        mol, atom_n + " " + atom_symbol + " " + shell[:2] + ".*"
                    )
                    # print(f"Atom {atom_n} ({shell[:2]}): ({indexing})")

                    s2 = s[indexing][:, indexing]
                    s21 = s[indexing] @ mo_coeff_loc_ryd_virt
                    sa = s21.T @ solve(s2, s21, assume_a="pos")
                    w, u = np.linalg.eigh(sa)
                    # print(w[-len(indexing):])
                    new_orb = mo_coeff_loc_ryd_virt @ u[:, -len(indexing) :]

                    if ryd_canonicalize:  # test diagonalizing the fock in this space:
                        f_mat = new_orb.T @ fock @ new_orb
                        w, u = np.linalg.eigh(f_mat)
                        new_orb = new_orb @ u

                    class_mo_coeff_loc_ryd_virt = np.hstack(
                        (class_mo_coeff_loc_ryd_virt, new_orb)
                    )

        if verbose:
            print(c, atom_shell_passed_class)
        if class_mo_coeff_loc_ryd_virt.shape[1] == 0:
            continue
        # reorthonormalize
        sigma = class_mo_coeff_loc_ryd_virt.T @ s @ class_mo_coeff_loc_ryd_virt
        sigma_eval, sigma_evec = np.linalg.eigh(sigma)
        if sigma_eval.size == 0:
            # Nothing to orthonormalize for this class.
            continue
        if np.min(sigma_eval) < 1e-4:
            print("Warning: sigma_eval min is", np.min(sigma_eval))
            print("sigma_eval:", sigma_eval)
        sigma_inv_half = sigma_evec @ np.diag(1.0 / np.sqrt(sigma_eval)) @ sigma_evec.T
        # class_mo_coeff_loc_ryd_virt = class_mo_coeff_loc_ryd_virt @ sigma_inv_half
        class_mo_coeff_loc_ryd_virt = class_mo_coeff_loc_ryd_virt @ sigma_inv_half

        # store final version
        new_mo_coeff_loc_ryd_virt = np.hstack(
            (new_mo_coeff_loc_ryd_virt, class_mo_coeff_loc_ryd_virt)
        )

        # remove class density from the remaining orbitals
        n_tokeep = mo_coeff_loc_ryd_virt.shape[1] - class_mo_coeff_loc_ryd_virt.shape[1]
        # n_toignore = mo_coeff_loc_ryd_virt.shape[0] - n_tokeep
        if verbose:
            print(f"n_tokeep = {n_tokeep}")
        if n_tokeep <= 0:
            break

        # many ways to do this:-
        # class_density = class_mo_coeff_loc_ryd_virt @ class_mo_coeff_loc_ryd_virt.T

        # first way:
        # remainder_ryd_virt_density = (np.eye(mo_coeff_loc_ryd_virt.shape[0]) - class_density @ s) @ mo_coeff_loc_ryd_virt @ mo_coeff_loc_ryd_virt.T
        # second way:
        # remainder_ryd_virt_density = mo_coeff_loc_ryd_virt @ mo_coeff_loc_ryd_virt.T - class_density
        # third way:
        # remainder_ryd_virt_C = (np.eye(mo_coeff_loc_ryd_virt.shape[0]) - class_density @ s) @ mo_coeff_loc_ryd_virt
        # remainder_ryd_virt_density = remainder_ryd_virt_C @ remainder_ryd_virt_C.T

        # eigvals, eigvecs = np.linalg.eigh(shalf @ remainder_ryd_virt_density @ shalf)
        # print(eigvals)
        # print('class_mo_coeff_loc_ryd_virt columns:', class_mo_coeff_loc_ryd_virt.shape[1])
        # n_toignore = mo_coeff_loc_ryd_virt.shape[0] - n_tokeep
        # print(f'n_toignore = {n_toignore}')
        # mo_coeff_loc_ryd_virt = sminhalf @ eigvecs[:, n_toignore:]

        # fourth way: (nicer because no shalf or sminhalf)
        all_ov_new = mo_coeff_loc_ryd_virt.T @ s @ class_mo_coeff_loc_ryd_virt
        remainder_ryd_virt_density = (
            np.eye(mo_coeff_loc_ryd_virt.shape[1]) - all_ov_new @ all_ov_new.T
        )
        eigvals, eigvecs = np.linalg.eigh(remainder_ryd_virt_density)
        # print(eigvals)
        mo_coeff_loc_ryd_virt = (
            mo_coeff_loc_ryd_virt @ eigvecs[:, class_mo_coeff_loc_ryd_virt.shape[1] :]
        )

        # print('mo_coeff_loc_ryd_virt columns:', mo_coeff_loc_ryd_virt.shape[1])

    # check orthonormality
    sigma = new_mo_coeff_loc_ryd_virt.T @ s @ new_mo_coeff_loc_ryd_virt
    sigma_eval, sigma_evec = np.linalg.eigh(sigma)
    if sigma_eval.size == 0:
        return new_mo_coeff_loc_ryd_virt
    if np.min(sigma_eval) < 1e-4:
        print("Warning: sigma_eval min is", np.min(sigma_eval))
        print("sigma_eval:", sigma_eval)

    return new_mo_coeff_loc_ryd_virt


def ao_search(mol, aolabel):
    import re

    aolabels = re.sub(" +", " ", aolabel.strip(), count=1)
    aolabels = re.compile(aolabels)
    baslst = [
        i for i, s in enumerate(mol.ao_labels(base=0)) if re.fullmatch(aolabels, s)
    ]
    # print(baslst)
    return baslst
