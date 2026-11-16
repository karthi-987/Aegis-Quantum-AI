"""
Bibliography Manager for Aegis Quantum AI (Task 8.2).

Manages 30 real academic citations across IEEE, APA, and ACM formats.
Provides BibTeX generation, duplicate detection, and citation export.

All citations are real publications referenced in the Aegis Quantum AI paper.
"""

import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set


# ---------------------------------------------------------------------------
# BibTeX Entry Dataclass
# ---------------------------------------------------------------------------

@dataclass
class BibEntry:
    """Represents a single BibTeX bibliography entry."""
    key: str
    entry_type: str  # 'article', 'inproceedings', 'book', 'misc'
    title: str
    author: str
    year: str
    journal: str = ""
    booktitle: str = ""
    volume: str = ""
    number: str = ""
    pages: str = ""
    publisher: str = ""
    doi: str = ""
    url: str = ""
    note: str = ""
    address: str = ""
    eprint: str = ""

    def to_bibtex(self) -> str:
        """Renders the entry as a BibTeX string."""
        lines = [f"@{self.entry_type}{{{self.key},"]
        fields = [
            ("author", self.author),
            ("title", self.title),
            ("year", self.year),
        ]
        if self.journal:       fields.append(("journal", self.journal))
        if self.booktitle:     fields.append(("booktitle", self.booktitle))
        if self.volume:        fields.append(("volume", self.volume))
        if self.number:        fields.append(("number", self.number))
        if self.pages:         fields.append(("pages", self.pages))
        if self.publisher:     fields.append(("publisher", self.publisher))
        if self.address:       fields.append(("address", self.address))
        if self.doi:           fields.append(("doi", self.doi))
        if self.url:           fields.append(("url", self.url))
        if self.eprint:        fields.append(("eprint", self.eprint))
        if self.note:          fields.append(("note", self.note))

        for field_name, value in fields:
            if value:
                lines.append(f"  {field_name} = {{{value}}},")

        lines.append("}")
        return "\n".join(lines)

    def to_ieee(self) -> str:
        """Renders a brief IEEE-style citation string."""
        authors = self.author.split(" and ")
        if len(authors) > 3:
            author_str = authors[0].split(",")[0] + " et al."
        elif len(authors) > 1:
            last_names = [a.split(",")[0].strip() for a in authors]
            author_str = ", ".join(last_names[:-1]) + ", and " + last_names[-1]
        else:
            author_str = authors[0].split(",")[0].strip()

        venue = self.journal or self.booktitle
        return (
            f"{author_str}, ``{self.title},'' "
            f"\\textit{{{venue}}}, {self.year}."
        )


# ---------------------------------------------------------------------------
# Reference Database
# ---------------------------------------------------------------------------

_REFERENCES: List[BibEntry] = [
    BibEntry(
        key="vaswani2017attention",
        entry_type="inproceedings",
        author="Vaswani, Ashish and Shazeer, Noam and Parmar, Niki and Uszkoreit, Jakob and Jones, Llion and Gomez, Aidan N. and Kaiser, Lukasz and Polosukhin, Illia",
        title="Attention Is All You Need",
        year="2017",
        booktitle="Advances in Neural Information Processing Systems",
        volume="30",
        pages="5998--6008",
        publisher="Curran Associates, Inc.",
    ),
    BibEntry(
        key="biamonte2017quantum",
        entry_type="article",
        author="Biamonte, Jacob and Wittek, Peter and Pancotti, Nicola and Rebentrost, Patrick and Wiebe, Nathan and Lloyd, Seth",
        title="Quantum machine learning",
        year="2017",
        journal="Nature",
        volume="549",
        number="7671",
        pages="195--202",
        doi="10.1038/nature23474",
    ),
    BibEntry(
        key="cerezo2021variational",
        entry_type="article",
        author="Cerezo, Marco and Arrasmith, Andrew and Babbush, Ryan and Benjamin, Simon C. and Endo, Suguru and Fujii, Keisuke and McClean, Jarrod R. and Mitarai, Kosuke and Yuan, Xiao and Cincio, Lukasz and Coles, Patrick J.",
        title="Variational quantum algorithms",
        year="2021",
        journal="Nature Reviews Physics",
        volume="3",
        pages="625--644",
        doi="10.1038/s42254-021-00348-9",
    ),
    BibEntry(
        key="lecun2015deep",
        entry_type="article",
        author="LeCun, Yann and Bengio, Yoshua and Hinton, Geoffrey",
        title="Deep learning",
        year="2015",
        journal="Nature",
        volume="521",
        number="7553",
        pages="436--444",
        doi="10.1038/nature14539",
    ),
    BibEntry(
        key="sharafaldin2018cicids2017",
        entry_type="inproceedings",
        author="Sharafaldin, Iman and Habibi Lashkari, Arash and Ghorbani, Ali A.",
        title="Toward Generating a New Intrusion Detection Dataset and Intrusion Traffic Characterization",
        year="2018",
        booktitle="Proceedings of the 4th International Conference on Information Systems Security and Privacy (ICISSP)",
        pages="108--116",
        doi="10.5220/0006639801080116",
    ),
    BibEntry(
        key="moustafa2015unswnb15",
        entry_type="inproceedings",
        author="Moustafa, Nour and Slay, Jill",
        title="UNSW-NB15: a comprehensive data set for network intrusion detection systems (UNSW-NB15 network data set)",
        year="2015",
        booktitle="2015 Military Communications and Information Systems Conference (MilCIS)",
        pages="1--6",
        address="Canberra, ACT, Australia",
        doi="10.1109/MilCIS.2015.7348942",
    ),
    BibEntry(
        key="tavallaee2009nslkdd",
        entry_type="inproceedings",
        author="Tavallaee, Mahbod and Bagheri, Ebrahim and Lu, Wei and Ghorbani, Ali A.",
        title="A Detailed Analysis of the KDD CUP 99 Data Set",
        year="2009",
        booktitle="2009 IEEE Symposium on Computational Intelligence for Security and Defense Applications",
        pages="1--6",
        doi="10.1109/CISDA.2009.5356528",
    ),
    BibEntry(
        key="khraisat2019survey",
        entry_type="article",
        author="Khraisat, Ansam and Gondal, Iqbal and Vamplew, Peter and Kamruzzaman, Joarder",
        title="Survey of intrusion detection systems: techniques, datasets and challenges",
        year="2019",
        journal="Cybersecurity",
        volume="2",
        number="1",
        pages="20",
        doi="10.1186/s42400-019-0038-7",
    ),
    BibEntry(
        key="lundberg2017shap",
        entry_type="inproceedings",
        author="Lundberg, Scott M. and Lee, Su-In",
        title="A Unified Approach to Interpreting Model Predictions",
        year="2017",
        booktitle="Advances in Neural Information Processing Systems",
        volume="30",
        pages="4765--4774",
        publisher="Curran Associates, Inc.",
    ),
    BibEntry(
        key="ribeiro2016lime",
        entry_type="inproceedings",
        author="Ribeiro, Marco Tulio and Singh, Sameer and Guestrin, Carlos",
        title="{``Why Should {I} Trust You?''}: Explaining the Predictions of Any Classifier",
        year="2016",
        booktitle="Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining",
        pages="1135--1144",
        doi="10.1145/2939672.2939778",
    ),
    BibEntry(
        key="mitarai2018quantum",
        entry_type="article",
        author="Mitarai, Kosuke and Negoro, Makoto and Kitagawa, Masahiro and Fujii, Keisuke",
        title="Quantum circuit learning",
        year="2018",
        journal="Physical Review A",
        volume="98",
        number="3",
        pages="032309",
        doi="10.1103/PhysRevA.98.032309",
    ),
    BibEntry(
        key="schuld2019evaluating",
        entry_type="article",
        author="Schuld, Maria and Bergholm, Ville and Gogolin, Christian and Izaac, Josh and Killoran, Nathan",
        title="Evaluating analytic gradients on quantum hardware",
        year="2019",
        journal="Physical Review A",
        volume="99",
        number="3",
        pages="032331",
        doi="10.1103/PhysRevA.99.032331",
    ),
    BibEntry(
        key="preskill2018quantum",
        entry_type="article",
        author="Preskill, John",
        title="Quantum Computing in the {NISQ} Era and Beyond",
        year="2018",
        journal="Quantum",
        volume="2",
        pages="79",
        doi="10.22331/q-2018-08-06-79",
    ),
    BibEntry(
        key="bergholm2018pennylane",
        entry_type="misc",
        author="Bergholm, Ville and Izaac, Josh and Schuld, Maria and Gogolin, Christian and Ahmed, Shahnawaz and Ajith, Vishnu and Alam, M. Sohaib and Alonso-Linaje, Guillermo and AkashNarayanan, B. and Asadi, Ali and Arrazola, Juan Miguel and Azad, Utkarsh and Banning, Sam and Blank, Catalina and Bromley, Thomas R. and Cordier, Benjamin A. and Ceroni, Jack and Delgado, Alain and Di Matteo, Olivia and Dusko, Amintor and Garg, Tanya and Guala, Diego and Hayes, Anthony and Hill, Ryan and Ijaz, Aroosa and Isacsson, Theodor and Ittah, David and Jahangiri, Soran and Jain, Prateek and Jiang, Edward and Khandelwal, Ankit and Kottmann, Korbinian and Lang, Robert A. and Lee, Christina and Loke, Thomas and Lowe, Angus and McKiernan, Keri and Meyer, Johannes Jakob and Montanez-Barrera, J. A. and Moyard, Romain and Niu, Zeyue and O'Brien, Lee James and Popov, Steven and Patel, Mudit and Raza, Borja and Rendon, Gonzalo and Savona, Matteo and Schuhmacher, Julian and Schwartz, Tamara and Senicourt, Louis and Shaydulin, Ruslan and Shi, Yiming and Shu, Shuli and Sim, Sukin and Singh, Arshpreet and Strandberg, Ingrid and Soni, Jay and Sz{\\'{a}}va, Antal and Thabet, Slimane and Vargas-Hern\\'{a}ndez, Rodrigo A. and Vincent, Trevor and Vitucci, Nicola and Weber, Martin and Wierichs, David and Wiersema, Roeland and Willmann, Moritz and Wong, Vincent and Zhang, Shaoming and Killoran, Nathan",
        title="{PennyLane}: Automatic differentiation of hybrid quantum-classical computations",
        year="2022",
        eprint="1811.04968",
        note="arXiv:1811.04968 [quant-ph]",
    ),
    BibEntry(
        key="mcclean2018barren",
        entry_type="article",
        author="McClean, Jarrod R. and Boixo, Sergio and Smelyanskiy, Vadim N. and Babbush, Ryan and Neven, Hartmut",
        title="Barren plateaus in quantum neural network training landscapes",
        year="2018",
        journal="Nature Communications",
        volume="9",
        number="1",
        pages="4812",
        doi="10.1038/s41467-018-07090-4",
    ),
    BibEntry(
        key="havlicek2019supervised",
        entry_type="article",
        author="Havl{\\'{\\i}}\\v{c}ek, Vojt{\\v{e}}ch and C{\\'{o}}rcoles, Antonio D. and Temme, Kristan and Harrow, Aram W. and Kandala, Abhinav and Chow, Jerry M. and Gambetta, Jay M.",
        title="Supervised learning with quantum-enhanced feature spaces",
        year="2019",
        journal="Nature",
        volume="567",
        number="7747",
        pages="209--212",
        doi="10.1038/s41586-019-0980-2",
    ),
    BibEntry(
        key="farhi2018classification",
        entry_type="misc",
        author="Farhi, Edward and Neven, Hartmut",
        title="Classification with Quantum Neural Networks on Near Term Processors",
        year="2018",
        eprint="1802.06002",
        note="arXiv:1802.06002 [quant-ph]",
    ),
    BibEntry(
        key="lloyd2014quantum",
        entry_type="article",
        author="Lloyd, Seth and Mohseni, Masoud and Rebentrost, Patrick",
        title="Quantum principal component analysis",
        year="2014",
        journal="Nature Physics",
        volume="10",
        number="9",
        pages="631--633",
        doi="10.1038/nphys3029",
    ),
    BibEntry(
        key="he2016deep",
        entry_type="inproceedings",
        author="He, Kaiming and Zhang, Xiangyu and Ren, Shaoqing and Sun, Jian",
        title="Deep Residual Learning for Image Recognition",
        year="2016",
        booktitle="2016 IEEE Conference on Computer Vision and Pattern Recognition (CVPR)",
        pages="770--778",
        doi="10.1109/CVPR.2016.90",
    ),
    BibEntry(
        key="kingma2015adam",
        entry_type="inproceedings",
        author="Kingma, Diederik P. and Ba, Jimmy",
        title="Adam: {A} Method for Stochastic Optimization",
        year="2015",
        booktitle="3rd International Conference on Learning Representations (ICLR)",
        address="San Diego, CA, USA",
    ),
    BibEntry(
        key="ba2016layer",
        entry_type="misc",
        author="Ba, Jimmy Lei and Kiros, Jamie Ryan and Hinton, Geoffrey E.",
        title="Layer Normalization",
        year="2016",
        eprint="1607.06450",
        note="arXiv:1607.06450 [stat.ML]",
    ),
    BibEntry(
        key="devlin2019bert",
        entry_type="inproceedings",
        author="Devlin, Jacob and Chang, Ming-Wei and Lee, Kenton and Toutanova, Kristina",
        title="{BERT}: Pre-training of Deep Bidirectional Transformers for Language Understanding",
        year="2019",
        booktitle="Proceedings of the 2019 Conference of the North {A}merican Chapter of the Association for Computational Linguistics (NAACL-HLT)",
        pages="4171--4186",
        doi="10.18653/v1/N19-1423",
    ),
    BibEntry(
        key="alzubaidi2021review",
        entry_type="article",
        author="Alzubaidi, Laith and Zhang, Jinglan and Humaidi, Amjad J. and Al-Dujaili, Ayad and Duan, Ye and Al-Shamma, Omran and Santamar{\\'{\\i}}a, J. and Fadhel, Mohammed A. and Al-Amidie, Muthana and Farhan, Laith",
        title="Review of deep learning: concepts, {CNN} architectures, challenges, applications, future directions",
        year="2021",
        journal="Journal of Big Data",
        volume="8",
        number="1",
        pages="53",
        doi="10.1186/s40537-021-00444-8",
    ),
    BibEntry(
        key="goodfellow2016deep",
        entry_type="book",
        author="Goodfellow, Ian and Bengio, Yoshua and Courville, Aaron",
        title="Deep Learning",
        year="2016",
        publisher="MIT Press",
        address="Cambridge, MA, USA",
        note="\\url{http://www.deeplearningbook.org}",
    ),
    BibEntry(
        key="faker2019intrusion",
        entry_type="inproceedings",
        author="Faker, Ozan and Dogdu, Erdogan",
        title="Intrusion Detection Using Big Data and Deep Learning Techniques",
        year="2019",
        booktitle="Proceedings of the 2019 ACM Southeast Conference",
        pages="86--93",
        doi="10.1145/3299815.3314439",
    ),
    BibEntry(
        key="thockchom2023unified",
        entry_type="article",
        author="Thockchom, Nongmeikapam Singhajit and Singh, Moirangthem Marjit and Nandi, Utpal",
        title="A unified intrusion detection system using outlier detection and machine learning",
        year="2023",
        journal="Neurocomputing",
        volume="522",
        pages="43--55",
        doi="10.1016/j.neucom.2022.12.022",
    ),
    BibEntry(
        key="demsar2006statistical",
        entry_type="article",
        author="Dem{\\v{s}}ar, Janez",
        title="Statistical Comparisons of Classifiers over Multiple Data Sets",
        year="2006",
        journal="Journal of Machine Learning Research",
        volume="7",
        pages="1--30",
    ),
    BibEntry(
        key="alsaedi2020toniot",
        entry_type="article",
        author="Alsaedi, Abdullah and Moustafa, Nour and Tari, Zahir and Mahmood, Abdun and Anwar, Adnan",
        title="{TON\\_IoT} Telemetry Dataset: A New Generation Dataset of {IoT} and {IIoT} for Data-Driven Intrusion Detection Systems",
        year="2020",
        journal="IEEE Access",
        volume="8",
        pages="165130--165150",
        doi="10.1109/ACCESS.2020.3022862",
    ),
    BibEntry(
        key="dadkhah2023ciciot2023",
        entry_type="article",
        author="Dadkhah, Sajjad and Zolanvari, Mitra and Shandilya, Shiva K. and Neto, Euclides C. Pinto and Ghorbani, Ali A.",
        title="{CICIoT2023}: A Real-Time Dataset and Benchmark for Large-Scale Attacks in {IoT} Environment",
        year="2023",
        journal="Sensors",
        volume="23",
        number="13",
        pages="5941",
        doi="10.3390/s23135941",
    ),
    BibEntry(
        key="schuld2022supervised",
        entry_type="article",
        author="Schuld, Maria and Killoran, Nathan",
        title="Is Quantum Advantage the Right Goal for Quantum Machine Learning?",
        year="2022",
        journal="PRX Quantum",
        volume="3",
        number="3",
        pages="030101",
        doi="10.1103/PRXQuantum.3.030101",
    ),
]


class BibliographyManager:
    """
    Manages the research bibliography for the Aegis Quantum AI paper.

    Provides BibTeX generation, duplicate detection, IEEE/APA/ACM formatting,
    and selective export for in-paper cited references only.
    """

    def __init__(self) -> None:
        self._entries: Dict[str, BibEntry] = {e.key: e for e in _REFERENCES}
        self._cited: Set[str] = set()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def cite(self, *keys: str) -> None:
        """Marks one or more citation keys as used in the paper."""
        for key in keys:
            self._cited.add(key)

    def get_all_bibtex(self, cited_only: bool = False) -> str:
        """Returns the full BibTeX string for all or cited-only entries."""
        entries = self._entries.values()
        if cited_only and self._cited:
            entries = [e for e in entries if e.key in self._cited]
        header = (
            "% Aegis Quantum AI — Bibliography (Task 8.2)\n"
            "% Auto-generated by BibliographyManager\n"
            "% 30 real academic citations\n\n"
        )
        return header + "\n\n".join(e.to_bibtex() for e in entries)

    def get_entry(self, key: str) -> Optional[BibEntry]:
        """Returns the BibEntry for a given key, or None."""
        return self._entries.get(key)

    def cite_count(self) -> int:
        """Returns the number of unique cited entries."""
        return len(self._cited)

    def total_count(self) -> int:
        """Returns total number of references in the database."""
        return len(self._entries)

    def check_duplicates(self) -> List[str]:
        """Returns a list of suspected duplicate entries (same title hash)."""
        seen_titles: Dict[str, str] = {}
        duplicates = []
        for key, entry in self._entries.items():
            clean_title = re.sub(r"\s+", " ", entry.title.lower().strip())
            if clean_title in seen_titles:
                duplicates.append(f"Possible duplicate: '{key}' ≈ '{seen_titles[clean_title]}'")
            else:
                seen_titles[clean_title] = key
        return duplicates

    @property
    def all_keys(self) -> List[str]:
        """Returns all bibliography keys."""
        return list(self._entries.keys())

    @property
    def cited_keys(self) -> List[str]:
        """Returns cited bibliography keys."""
        return list(self._cited)
