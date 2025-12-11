--
-- PostgreSQL database dump
--

\restrict e2Vn0DVINVN8f5NI3ePk5mc0oiS4HNhvFZpdabHtj6rPmWZg8tYGTcToUkkmJuY

-- Dumped from database version 16.11 (Debian 16.11-1.pgdg12+1)
-- Dumped by pg_dump version 16.11 (Debian 16.11-1.pgdg12+1)

SET statement_timeout = 0;
SET lock_timeout = 0;
SET idle_in_transaction_session_timeout = 0;
SET client_encoding = 'UTF8';
SET standard_conforming_strings = on;
SELECT pg_catalog.set_config('search_path', '', false);
SET check_function_bodies = false;
SET xmloption = content;
SET client_min_messages = warning;
SET row_security = off;

SET default_tablespace = '';

SET default_table_access_method = heap;

--
-- Name: data_rag_embeddings_ollama; Type: TABLE; Schema: public; Owner: postgres
--

CREATE TABLE public.data_rag_embeddings_ollama (
    id bigint NOT NULL,
    text character varying NOT NULL,
    metadata_ json,
    node_id character varying,
    embedding public.vector(1024),
    text_search_tsv tsvector GENERATED ALWAYS AS (to_tsvector('english'::regconfig, (text)::text)) STORED
);


ALTER TABLE public.data_rag_embeddings_ollama OWNER TO postgres;

--
-- Name: data_rag_embeddings_ollama_id_seq; Type: SEQUENCE; Schema: public; Owner: postgres
--

CREATE SEQUENCE public.data_rag_embeddings_ollama_id_seq
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1;


ALTER SEQUENCE public.data_rag_embeddings_ollama_id_seq OWNER TO postgres;

--
-- Name: data_rag_embeddings_ollama_id_seq; Type: SEQUENCE OWNED BY; Schema: public; Owner: postgres
--

ALTER SEQUENCE public.data_rag_embeddings_ollama_id_seq OWNED BY public.data_rag_embeddings_ollama.id;


--
-- Name: data_rag_embeddings_ollama id; Type: DEFAULT; Schema: public; Owner: postgres
--

ALTER TABLE ONLY public.data_rag_embeddings_ollama ALTER COLUMN id SET DEFAULT nextval('public.data_rag_embeddings_ollama_id_seq'::regclass);


--
-- Name: data_rag_embeddings_ollama data_rag_embeddings_ollama_pkey; Type: CONSTRAINT; Schema: public; Owner: postgres
--

ALTER TABLE ONLY public.data_rag_embeddings_ollama
    ADD CONSTRAINT data_rag_embeddings_ollama_pkey PRIMARY KEY (id);


--
-- Name: rag_embeddings_ollama_idx; Type: INDEX; Schema: public; Owner: postgres
--

CREATE INDEX rag_embeddings_ollama_idx ON public.data_rag_embeddings_ollama USING gin (text_search_tsv);


--
-- Name: rag_embeddings_ollama_idx_1; Type: INDEX; Schema: public; Owner: postgres
--

CREATE INDEX rag_embeddings_ollama_idx_1 ON public.data_rag_embeddings_ollama USING btree (((metadata_ ->> 'ref_doc_id'::text)));


--
-- PostgreSQL database dump complete
--

\unrestrict e2Vn0DVINVN8f5NI3ePk5mc0oiS4HNhvFZpdabHtj6rPmWZg8tYGTcToUkkmJuY

