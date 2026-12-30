"""MoleditPy's own document around the opening of an output file.

Opening another file starts a new document, as MoleditPy's own loaders do: unsaved work
is offered for saving, and nothing of the old document stays behind the new structure.
This file is the same in the ORCA, Gaussian, GAMESS, Molden, Quantum ESPRESSO and VASP
analyzers.
"""

import os


def is_same_file(path, other):
    """Whether both paths name one file; False when either is empty."""
    if not path or not other:
        return False
    return os.path.normcase(os.path.abspath(path)) == os.path.normcase(
        os.path.abspath(other)
    )


def has_document(mw):
    """Whether a file or a molecule is open in MoleditPy."""
    if getattr(getattr(mw, "init_manager", None), "current_file_path", None):
        return True
    if getattr(getattr(mw, "view_3d_manager", None), "current_mol", None) is not None:
        return True
    data = getattr(getattr(mw, "state_manager", None), "data", None)
    return bool(getattr(data, "atoms", None))


def confirm_new_document(mw):
    """Let MoleditPy offer to save unsaved work; False if the user cancels."""
    check = getattr(getattr(mw, "state_manager", None), "check_unsaved_changes", None)
    return not callable(check) or bool(check())


def clear_document(mw):
    """Empty the document as File > New does, after confirm_new_document()."""
    clear = getattr(getattr(mw, "edit_actions_manager", None), "clear_all", None)
    if callable(clear):
        clear(skip_check=True)


def start_history(mw):
    """Make the structure just drawn the first undo state of a saved document.

    clear_document() leaves an empty document there, which the first undo would restore.
    """
    state = getattr(mw, "state_manager", None)
    reset = getattr(state, "reset_undo_stack", None)
    if not callable(reset):
        return
    reset()
    mw.set_has_unsaved_changes(False)  # the reset marks the document as changed
    state.update_window_title()
