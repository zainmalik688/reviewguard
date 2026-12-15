import zipfile

from reviewguard.prepare_op_spam import read_zip


def test_read_zip_takes_labels_from_folder_names(tmp_path):
    path = tmp_path / "op_spam_v1.4.zip"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("op_spam_v1.4/LICENSE", "licence text")
        archive.writestr("op_spam_v1.4/negative_polarity/deceptive_from_MTurk/fold1/d_hilton_1.txt", " Bad stay. \n")
        archive.writestr("op_spam_v1.4/positive_polarity/truthful_from_TripAdvisor/fold5/t_hyatt_9.txt", "Lovely.")
    df = read_zip(path).sort_values("fold").reset_index(drop=True)
    assert len(df) == 2
    assert df.loc[0].to_dict() == {"text": "Bad stay.", "deceptive": "deceptive", "polarity": "negative",
                                   "hotel": "hilton", "fold": 1}
    assert df.loc[1, "deceptive"] == "truthful" and df.loc[1, "hotel"] == "hyatt"
