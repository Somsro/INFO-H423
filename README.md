# INFO_H423

## Getting started

### Installing dependencies

**Option 1: uv**

Ensure [`uv`](https://docs.astral.sh/uv/) is installed following their [official documentation](https://docs.astral.sh/uv/getting-started/installation/).

Create a virtual environment, and install the required dependencies using _sync_:

```bash
uv sync
```

Then, activate the virtual environment:

| OS | Command |
| --- | --- |
| MacOS | ```source .venv/bin/activate``` |
| Windows | ```.venv\Scripts\activate``` |

**Option 2: pip**

Install the python dependencies with [pip](https://pypi.org/project/pip/):

```bash
python3 -m venv .venv
```

Then activate the virtual environment:

| OS | Command |
| --- | --- |
| MacOS | ```source .venv/bin/activate``` |
| Windows | ```.venv\Scripts\activate``` |

Install the required dependencies:

```bash
pip install -e ".[dev]"
```

### Running Dagster

Start the Dagster UI web server:

```bash
dg dev
```

Open http://localhost:3000 in your browser to see the project.

## Learn more

To learn more about this template and Dagster in general:

- [Dagster Documentation](https://docs.dagster.io/)
- [Dagster University](https://courses.dagster.io/)
- [Dagster Slack Community](https://dagster.io/slack)


## Cleaning
- Only valid eans : H1556792 (bière) found with null attributes in product_reference as well as is_top in product_top.
- For a same ean on different .parquet files, product_name could differ. Thus making it hard to validate that a same ean was always for the same product. 

## Note idée Robin
### Daily sailes forecasting :
- utiliser le fait de rajouter is_top parameter dans les features pour voir si ca améliore les résultats. (jointure (EAN, date) entre product_top et pickup_point_order).
- Ne pas interpeter 0 ventes = 0 demande à cause d'un manque de stock -> parametre is_out_of_stock dans les features ?
- Y a des features qui sont impossible pour nous d'analyser (genre si le produit est en promo (enft peut etre que si pour ça), si le produit est en haut de la liste, comparer le prix actuel avec le prix moyen des produits similaire, etc...). 
- Does HHM knows if product are in hot deal for tmrw or the actual day ? L'assumption va faire si hot deal est un feature pour le jour actuel ou bien si ça peut aider pour le lendemain.   
- Choice of model : local or global.  
Local model : one model per product -> can be a problem for new products since it requires lot of data of that specific product. Solution : could go to lower granularity such as product category. but it would bring a heavy assumption that clients strictly buy off product_category rather than the brand.  
Global model : one model for all products with LightGBM so we could work with products individually. For ex if there is a new product at a pickup point, we could use the info's of how this product sold in the past in other pickup points.That allows to not make the assumption that clients will buy anything as long as it's in a product category (for ex a client does not care if it's knorr, as long as it's in the same category he would buy it. + other problem : why would he choose knorr over another brand ? how to predict his choice ?).  
Cons of LightGBM : struggle with trends extrapolation. But we could use a hybrid model with LightGBM and Prophet to capture trends. prophet predicts trend and seasonality, give the prediction to LightGBM as a feature.
- Faire une comparaison entre lightGBM et juste moyenne des 4 derniers jours ou moyenne mobile sur 7 jours (prendre la moyenne des 4 derniers mercredi pour predict le mercredi prochain par exemple). Comme ça on sait si le modele est vrm utile ou pas.
- Assumption : Si il n'y a eu aucune vente d'un produit dans aucun pickup point, c'est que la ville était fermée. (donc on ne dit pas qu'on a vendu 0 produit alors que en fait c'était fermé, comme ça le model ne va pas apprendre que 0 vente = 0 demande). Par contre, si y a eu au moins 1 vente dans un pick up, on les suppose tous ouverts. (c'est qd mm une heavy assumption mais on est obligé de faire ça vu qu'on a pas d'info sur les jours de fermeture).
- (Probleme : impossible de savoir le stock qu'a un pickup point au début du jour. Enft si je crois on peut savoir avec la table snapshot) Assumption : on suppose que le stock est commun entre les pickup points. Donc si il y a eu une vente de ce produit dans un pickup point, c'est que le stock était != 0
- Faut faire gaffe que si le remaining stock == 0 alors qu'au début on avait du stock, ça limite nos vente qu'on peut interpreter comme une demande nulle. Or si on avait + de stock peut etre on aurait vendu plus.
- Granularité city x product_concept far better than pickup point x product_concept. So instead we train a model on the 1st granularity and then we calculate the share of each pickup point.
- If at least of product of a product_concept is "on top", then we consider the whole product_concept as "on top". (it is too big of an assumption to have the same logic for main_category because it is too broad).
- A product_concept is considered "is_top" True if at least 1 product of this product_concept has is_top True.
- The test set is the newest of the data. So if there is a product_concept that was never sold before, the model will struggle to predict it.
- On supprime 4 pickup points (cf9122e336ffe78c, be903990255560d6, f46feb23542f588a et b73fc63876e68b0b), soit fermé définitivement (> 20mois n'ont plus rien vendu), soit ils ne vendent pas bcp (150 lignes en 6mois), sur 24 pickup points c'est ok. (handmade checking)
- Mapping pickup_point_hash -> int :
pickup_point	pickup_point_hash
1	142edab1280b2246
2	88a117b70eadde69
3	092a6887b4c84db6
4	0e7ecfc90eb1dd42
5	18a21561ec87a9b3
6	1a1c842a643d33ce
7	2542941672fd21b8
8	2e815a32c23cc1e2
9	48db013424cf43ec
10	545ae77e2a832964
11	78a2806cc9346b6e
12	b3233bd3323f1aee
13	c725efe5d28aff6d
14	cbcb62162e461101
15	f8aa98ac894848ac
16	588107787914e4be
17	f4be5324d14ecdea
18	921c577da2e00dc7
19	b230cb3e84c725e3
20	213485bdd1fef517
- Holidays : taken from the package holidays in belgium.
- School_holidays : taken from official belgium school holidays in Bruxelles.
- If a bio label for a product is missing, we consider it as not bio (about 7% of the products have a missing bio label).


### Explication du code
- src/assets/panel.py : contient les fonctions pour créer le panel de données sous la forme : pickup_point x date x level (category ou concept) x units. ça a été créé à partir des tables fact_sales, fact_availability, dim_product et dim_pickup_point. Les units = 0 doivent toujours être interprêtés comme une vente nule alors qu'il y avait des produits en stock car j'ai fait en sorte de retirer les lignes pour les jours où il n'y a pas de stock ou que le pickup point était fermé.  
Étape 1 : Créer le panel (pickup_points, date, units_sold, is_open). is_open = False quand aucun des pickup points n'ont fait de vente. (Implication : si tout les pickup points sont fermés sauf 1, on considère quand même que tout les pickup points sont ouverts. C'est un heavy assumption mais on est obligé pour pas que le modele voit units_sold = 0 --> demande = 0).  
Étape 2 : Créer le panel (pickup_point, date, level, units_sold). level = category ou concept.
Étape 3 : Créer les features. D'abords celle dispo sur le panel (genre unit_lag_14). Puis on rajoute les features dispo dans dim_calendar (is_holiday, weekday etc...) et dans dim_product is_top.
Étpae 4 : Split les data, 80% train, 20% test. Le test set sont les 20% dates les plus récentes pour l'instant.



